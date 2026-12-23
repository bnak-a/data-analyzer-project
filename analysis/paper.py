"""Pretend-money trading: the same rules as the backtest, run bar by bar on live prices.

There is no broker connection anywhere in this module and it cannot place an order. It keeps
a pretend account per stock, asks the rule what to hold each time a price bar completes,
and fills at a price seen AFTER that bar closed, so the test does not trade on a price it
could not have had.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from regression import fit_ols
from simulation import BARS_PER_DAY, BARS_PER_YEAR, bar_slots, fit_history_model, parse_chart, to_bars
from trading import INTRADAY, STRATEGIES, refine, sessions_from_index

from .pipeline import trading_hours_only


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
        """Go all in or all out at `price`. Returns "BUY", "SELL" or None."""
        cost = self.cost_bps / 1e4
        if target > 0 and self.shares == 0:
            before = self.cash
            self.shares, self.cash = self.cash * (1 - cost) / price, 0.0
            self.entry = {"time": str(time), "price": price, "equity": before}
            return "BUY"
        if target == 0 and self.shares > 0:
            self.cash, self.shares = self.shares * price * (1 - cost), 0.0
            self.trades.append({
                "ticker": self.ticker, "bought": self.entry["time"], "buy_price": self.entry["price"],
                "sold": str(time), "sell_price": price,
                "net_bps": 1e4 * (self.cash / self.entry["equity"] - 1),
                "profit": self.cash - self.entry["equity"]})
            self.entry = None
            return "SELL"
        return None

    def on_bar(self, bars: pd.Series, plan: Plan, price: float, time,
               today_close: pd.Timedelta) -> str | None:
        """Act on a newly completed bar (the last one in `bars`), filling at `price`, seen at
        `time`, which must not be earlier than the bar's close."""
        stamp = str(bars.index[-1])
        if stamp <= self.last_bar:
            return None
        if pd.Timestamp(time) < bars.index[-1]:
            raise ValueError("fill price is older than the signal")
        self.last_bar = stamp
        action = self.rebalance(target_position(bars, plan, today_close), price, time)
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
    bars = to_bars(parse_chart(chart))
    return Quote(bars[bars.index <= now], float(meta["regularMarketPrice"]), now,
                 local(reg["start"]), local(reg["end"]))


def replay(chart: dict, account: Account, strategy: str, days: int, seed: int = 0) -> Plan:
    """Trade the last `days` days as if live: settings fitted only on earlier bars, each
    signal filled at the next bar's opening price."""
    close = to_bars(parse_chart(chart))
    open_ = to_bars(parse_chart(chart, field="open"), how="first")
    dates = close.index.normalize()
    keep = np.unique(dates)[-days:]
    first = int(np.argmax(dates >= keep[0]))
    plan = make_plan(close.iloc[:first], strategy, account.cost_bps, seed)
    last_of_day = pd.Series(close.index, index=dates).groupby(level=0).max()
    for i in range(first, len(close) - 1):
        if dates[i + 1] != dates[i]:
            continue  # last bar of the day: nothing trades after it
        nxt = open_.reindex([close.index[i + 1]]).iloc[0]
        price = float(nxt if np.isfinite(nxt) else close.iloc[i + 1])
        end = last_of_day[dates[i]]
        account.on_bar(close.iloc[: i + 1], plan, price, close.index[i], end - end.normalize())
    return plan


__all__ = ["Account", "Plan", "Quote", "asdict", "make_plan", "read_quote", "replay",
           "target_position"]
