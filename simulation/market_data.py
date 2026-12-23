"""Fit the GBM simulator to a real stock: load prices, cut them into bars,
estimate annualized mu and sigma from intraday returns.

Overnight gaps: the move from one day's last bar to the next day's first bar spans
~17.5 hours of closed market, not 5 minutes, so it is dropped by default rather than
counted as one bar. Brennan chose trading-hours-only volatility (2026-12-20), since the
simulator models trading hours only; pass drop_overnight=False to keep the gaps.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .gbm import BAR_MINUTES, BARS_PER_DAY, DT, GBMEstimate, estimate_from_log_returns


SESSION = pd.Timedelta(minutes=BAR_MINUTES * BARS_PER_DAY)  # 6.5 hours


def load_prices_csv(path, time_col="Datetime", price_col="Close"):
    """Read a CSV of timestamped prices into a float Series indexed by timestamp."""
    df = pd.read_csv(path, parse_dates=[time_col])
    s = df.set_index(time_col)[price_col].astype(float).sort_index()
    return s[~s.index.duplicated()].dropna()


def fetch_prices(ticker, period="60d", interval="5m"):
    """Download regular-session intraday closes from Yahoo Finance's chart endpoint.

    Yahoo serves 5-minute bars for roughly the last 60 days. Timestamps are converted to exchange-local time and moved to each bar's END, so a close is stamped
    with the time it was observed. Uses only the standard library (no yfinance).
    """
    return parse_chart(fetch_chart(ticker, period, interval), interval, name=ticker)


def fetch_chart(ticker, period="60d", interval="5m") -> dict:
    """Raw Yahoo chart result: bars plus "meta" (latest price, today's session times)."""
    import json
    import urllib.parse
    import urllib.request

    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
           f"?interval={interval}&range={period}&includePrePost=false")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.load(resp)
    chart = payload.get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise ValueError(f"no data returned for {ticker!r}: {chart.get('error')}")
    return chart["result"][0]


def parse_chart(res, interval="5m", name=None, field="close") -> pd.Series:
    """Regular-session closes (or opens) from fetch_chart(), stamped at each bar's end."""
    tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
    values = res["indicators"]["quote"][0][field]
    step = pd.Timedelta(interval.replace("m", "min"))
    start = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None)
    s = pd.Series(values, index=start + step, dtype=float, name=name)
    reg = res["meta"].get("currentTradingPeriod", {}).get("regular")
    if reg:  # drop the stray print stamped after the closing bell
        # Session start + 6.5 hours, not today's own end: on a half day that end is 13:00
        # and would cut every past afternoon.
        open_ = pd.Timestamp(reg["start"], unit="s", tz="UTC").tz_convert(tz).tz_localize(None)
        tod = s.index - s.index.normalize()
        bell = open_ - open_.normalize() + SESSION
        before = start - start.normalize() < bell
        s.index = s.index.where(tod <= bell, s.index.normalize() + bell)  # 15:30-16:00 hour bar
        s = s[before]
    s = s.dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def to_bars(prices, minutes=BAR_MINUTES, how="last"):
    """Last (or how="first") price in each `minutes`-long bar. Empty bars (market closed) are
    dropped. A bar still in progress is included, stamped with the time it will end."""
    bars = prices.resample(f"{minutes}min", label="right", closed="right")
    return bars.agg(how).dropna()


def calibrate(prices, dt=DT, drop_overnight=True):
    """Estimate annualized GBM mu and sigma from a timestamped bar series.

    prices: Series of bar closes indexed by timestamp (e.g. to_bars(fetch_prices("AAPL"))).
    """
    prices = prices.dropna()
    r = np.diff(np.log(prices.to_numpy(dtype=float)))
    if drop_overnight:
        days = pd.DatetimeIndex(prices.index).normalize()
        r = r[days[1:] == days[:-1]]
    return estimate_from_log_returns(r, dt)


__all__ = ["GBMEstimate", "SESSION", "calibrate", "fetch_chart", "fetch_prices", "load_prices_csv",
           "parse_chart", "to_bars"]
