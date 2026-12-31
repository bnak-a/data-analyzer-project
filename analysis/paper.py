"""Pretend-money trading: the same rules as the backtest, run bar by bar on live prices.

There is no broker connection anywhere in this module and it cannot place an order. It keeps
a pretend account per stock, asks the rule what to hold each time a price bar completes,
and fills at a price seen AFTER that bar closed, so the test does not trade on a price it
could not have had.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from regression import fit_ols
from simulation import BARS_PER_DAY, BARS_PER_YEAR, bar_slots, fit_history_model, parse_chart, to_bars
from trading import INTRADAY, STRATEGIES, refine, sessions_from_index
from trading.rules import TIMEFRAMES, clean_strategy, describe, run

from .pipeline import trading_hours_only
from .verdict import Stock, lock_bar, on_bars


@dataclass
class Plan:
    """What to trade and what the simulations said to expect from it."""

    strategy: str
    params: dict
    sim_net_bps: float
    sim_t: float
    trade: bool   # did the simulated profit clear its costs?
    fitted_to: str


def make_plan(bars: pd.Series, strategy: str = "auto", cost_bps: float = 1.0,
              seed: int = 0) -> Plan:
    """Fit the history model on all `bars`, refine the rule(s) on simulated paths. "auto"
    takes whichever rule did best there."""
    bars = trading_hours_only(bars.dropna())
    model = fit_history_model(bars.to_numpy(float), *bar_slots(bars.index))
    names = INTRADAY if strategy == "auto" else (strategy,)
    runs = [refine(model, n, cost_bps, seed=seed) for n in names]
    r = max(runs, key=lambda x: x.sim_sharpe[x.best])
    return Plan(r.strategy, r.params, r.sim_net_bps, r.sim_t, r.trade, str(bars.index[-1])[:16])


@dataclass
class RulePlan:
    """A strategy described with rules (trading.rules), such as a Nasdaq preset. Nothing is fitted."""

    strategy: dict
    fund: str | None = None  # whose prices the "against the market" conditions need

    @classmethod
    def new(cls, strategy: dict, fund: str) -> "RulePlan":
        s = clean_strategy(strategy, TIMEFRAMES["5m"])
        if s["exit"]["end_of_day"]:
            # Live, the closing price is only known once it is too late to trade at it, so get
            # out one bar earlier than a market-on-close order would.
            s["exit"]["end_of_day"] = True
        return cls(s, fund if any(c["type"] == "versus" for c in s["entry"] + s["exit"]["when"]) else None)

    @property
    def text(self) -> str:
        return describe(self.strategy)


def rule_position(bars: pd.DataFrame, plan: RulePlan, today_close: pd.Timedelta,
                  fund: pd.DataFrame | None = None) -> tuple[int, bool]:
    """(1 bought, -1 shorted or 0 cash after the last completed bar, whether that bar opened it).
    `bars` has columns close and open. The rest of the day is filled in with the last price, so the
    rules know how far away the close is; what they do on those made-up bars is ignored."""
    tf, now = TIMEFRAMES["5m"], bars.index[-1]
    rest = pd.date_range(now, now.normalize() + today_close, freq="5min")[1:]
    if len(rest) < 2:
        return 0, False  # too late in the day to hold anything
    if fund is not None and now not in fund.index:
        raise ValueError(f"no market price yet for {now:%H:%M}")
    pad = lambda b: pd.concat([b, pd.DataFrame(float(b.close.iloc[-1]), rest, ["close", "open"])])
    full = pad(bars[["close", "open"]])
    stock = Stock.from_series("live", tf, full.close, full.open)
    m = stock.market()
    if plan.fund:
        full = pad(fund.loc[:now, ["close", "open"]])
        ref = on_bars(Stock.from_series(plan.fund, tf, full.close, full.open), stock.index)
        if ref is None:
            raise ValueError("the market fund lacks prices for these bars")
        m = replace(m, ref=ref.close[None])
    tr = run(plan.strategy, m, tf)
    t = stock.index.get_loc(now)
    k = np.flatnonzero((tr.buy <= t) & (tr.sell > t))
    return (int(tr.sign[k[0]]), bool(tr.buy[k[0]] == t)) if len(k) else (0, False)


def target_position(bars: pd.Series, plan: Plan, today_close: pd.Timedelta) -> float:
    """What the rule wants to hold after the last completed bar: 1 = invested, 0 = cash."""
    bars = trading_hours_only(bars.iloc[-4 * BARS_PER_DAY:])  # more than any warm-up needs
    s = sessions_from_index(bars.index, today_close=today_close)
    return float(STRATEGIES[plan.strategy](bars.to_numpy(float), sessions=s, **plan.params)[0, -1])


@dataclass
class Account:
    """One stock's pretend money. JSON-ready through asdict()."""

    ticker: str
    start_cash: float = 10_000.0
    cost_bps: float = 1.0
    cash: float = 10_000.0
    shares: float = 0.0
    last_bar: str = ""
    entry: dict | None = None
    trades: list[dict] = field(default_factory=list)
    marks: list[dict] = field(default_factory=list)  # one per bar: time, price, equity

    @classmethod
    def new(cls, ticker: str, cash: float, cost_bps: float) -> "Account":
        return cls(ticker, cash, cost_bps, cash)

    def equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def rebalance(self, target: float, price: float, time) -> str | None:
        """Go all in or all out at `price`. A target of -1 shorts as many dollars of the stock as the
        account holds. Returns "BUY", "SELL", "SHORT", "COVER" or None."""
        cost = self.cost_bps / 1e4
        if self.shares < 0 and target >= 0:
            self.cash, self.shares = self.cash + self.shares * price * (1 + cost), 0.0
            self.trades.append({
                "ticker": self.ticker, "bought": str(time), "buy_price": price,
                "sold": self.entry["time"], "sell_price": self.entry["price"],
                "net_bps": 1e4 * (self.cash / self.entry["equity"] - 1),
                "profit": self.cash - self.entry["equity"], "side": "short"})
            self.entry = None
            return "COVER"
        if target < 0 and self.shares == 0:
            before = self.cash
            self.shares = -before * (1 - cost) / price
            self.cash = 2 * before * (1 - cost)
            self.entry = {"time": str(time), "price": price, "equity": before}
            return "SHORT"
        if target > 0 and self.shares == 0:
            before = self.cash
            self.shares, self.cash = self.cash * (1 - cost) / price, 0.0
            self.entry = {"time": str(time), "price": price, "equity": before}
            return "BUY"
        if target <= 0 and self.shares > 0:
            self.cash, self.shares = self.shares * price * (1 - cost), 0.0
            self.trades.append({
                "ticker": self.ticker, "bought": self.entry["time"], "buy_price": self.entry["price"],
                "sold": str(time), "sell_price": price,
                "net_bps": 1e4 * (self.cash / self.entry["equity"] - 1),
                "profit": self.cash - self.entry["equity"]})
            self.entry = None
            return "SELL"
        return None

    def on_bar(self, bars, plan: Plan | RulePlan, price: float, time,
               today_close: pd.Timedelta, fund: pd.DataFrame | None = None) -> str | None:
        """Act on a newly completed bar (the last one in `bars`), filling at `price`, seen at
        `time`, which must not be earlier than the bar's close. A RulePlan needs `bars` with
        opening prices too, and maybe the market fund's."""
        stamp = str(bars.index[-1])
        if stamp <= self.last_bar:
            return None
        if pd.Timestamp(time) < bars.index[-1]:
            raise ValueError("fill price is older than the signal")
        if isinstance(plan, RulePlan):
            target, fresh = rule_position(bars, plan, today_close, fund)
            if self.shares == 0 and not fresh:
                target = 0  # the signal came before this program could trade it
        else:
            target = target_position(bars, plan, today_close)
        self.last_bar = stamp
        action = self.rebalance(target, price, time)
        self.marks.append({"time": stamp, "price": price, "equity": self.equity(price)})
        return action

    def scorecard(self) -> dict:
        """Accuracy so far, plus the QR alpha test once there is a day of bars."""
        net = np.array([t["net_bps"] for t in self.trades])
        m = pd.DataFrame(self.marks, columns=["time", "price", "equity"])
        out = {"ticker": self.ticker, "bars": len(m), "trades": len(net),
               "win_rate": float(np.mean(net > 0)) if len(net) else float("nan"),
               "avg_net_bps": float(net.mean()) if len(net) else float("nan"),
               "profit": float(m.equity.iloc[-1] - self.start_cash) if len(m) else 0.0,
               "alpha_annual": float("nan"), "alpha_t": float("nan")}
        if len(m) > BARS_PER_DAY and len(net):
            day = pd.to_datetime(m.time).dt.normalize()
            same = (day == day.shift()).to_numpy()[1:]  # overnight moves are not traded
            x = m.price.pct_change().to_numpy()[1:][same]
            y = m.equity.pct_change().to_numpy()[1:][same]
            fit = fit_ols(np.column_stack([np.ones_like(x), x]), y, names=("alpha", "beta"))
            out["alpha_annual"] = float(fit.beta[0] * BARS_PER_YEAR)
            out["alpha_t"] = float(fit.tvalues[0])
        return out


@dataclass
class Quote:
    """One live look at a stock."""

    bars: pd.Series              # completed bars only
    price: float                 # latest trade
    time: pd.Timestamp           # when that trade happened, exchange-local
    open: pd.Timestamp           # the session Yahoo calls current
    close: pd.Timestamp
    prices: pd.DataFrame | None = None  # the same bars with their opening prices

    @property
    def close_tod(self) -> pd.Timedelta:
        return self.close - self.close.normalize()


def read_quote(chart: dict) -> Quote:
    """A bar counts as completed only once a trade at or after its end has been seen, so the
    latest price is always from after the signal, however delayed the feed is."""
    meta = chart["meta"]
    tz = meta.get("exchangeTimezoneName", "America/New_York")
    local = lambda s: pd.Timestamp(s, unit="s", tz="UTC").tz_convert(tz).tz_localize(None)
    now = local(meta["regularMarketTime"])
    reg = meta["currentTradingPeriod"]["regular"]
    prices = open_close(chart)
    prices = prices[prices.index <= now]
    return Quote(prices.close, float(meta["regularMarketPrice"]), now,
                 local(reg["start"]), local(reg["end"]), prices)


def open_close(chart: dict) -> pd.DataFrame:
    close = to_bars(parse_chart(chart))
    open_ = to_bars(parse_chart(chart, field="open"), how="first").reindex(close.index)
    return pd.DataFrame({"close": close, "open": open_.fillna(close)})


def replay(chart: dict, account: Account, strategy: str | RulePlan, days: int, seed: int = 0,
           fund: dict | None = None) -> Plan | RulePlan:
    """Trade the last `days` days as if live: settings fitted only on earlier bars, each
    signal filled at the next bar's opening price. `fund` is the market fund's chart.

    A RulePlan stops before the days app.py locks for its final test, so that a replay cannot give
    away how the same rules do on them."""
    prices, rules = open_close(chart), isinstance(strategy, RulePlan)
    if rules:
        prices = prices.iloc[: lock_bar(Stock.from_series("replay", TIMEFRAMES["5m"], prices.close,
                                                          prices.open))]
    close = prices.close
    fund = open_close(fund) if fund and rules and strategy.fund else None
    open_ = to_bars(parse_chart(chart, field="open"), how="first")
    dates = close.index.normalize()
    keep = np.unique(dates)[-days:]
    first = int(np.argmax(dates >= keep[0]))
    plan = strategy if rules else make_plan(close.iloc[:first], strategy, account.cost_bps, seed)
    last_of_day = pd.Series(close.index, index=dates).groupby(level=0).max()
    for i in range(first, len(close) - 1):
        if dates[i + 1] != dates[i]:
            continue  # last bar of the day: nothing trades after it
        nxt = open_.reindex([close.index[i + 1]]).iloc[0]
        price = float(nxt if np.isfinite(nxt) else close.iloc[i + 1])
        end = last_of_day[dates[i]]
        if fund is not None and close.index[i] not in fund.index:
            continue
        account.on_bar((prices if rules else close).iloc[: i + 1], plan, price, close.index[i],
                       end - end.normalize(), fund)
    return plan


__all__ = ["Account", "Plan", "Quote", "RulePlan", "asdict", "make_plan", "read_quote", "replay",
           "rule_position", "target_position"]
