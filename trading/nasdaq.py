"""Ready-made short-window strategies for the Nasdaq-100, taken from published research.

No large firm publishes the rules it trades. Each entry here follows a paper that describes the
same idea, and says which firms are known for that kind of trading, what was simplified, and what
is known about how well it held up. docs/nasdaq_strategies.md has the research and the sources,
including what those firms do that price bars cannot reproduce.

The settings are the papers' own where they give them. They were not tuned on Nasdaq prices here.
"""

from __future__ import annotations

FUND = "QQQ"  # holds the Nasdaq-100
# 20 of the largest Nasdaq-100 companies on 2026-12-29, leaving out second share classes and those
# listed too recently to have a history. Today's largest are yesterday's winners.
LARGEST = ("AAPL NVDA MSFT AMZN TSLA MU AMD META WMT AVGO GOOGL CSCO ASML PLTR COST PANW INTC CRWD "
           "TXN NFLX").split()


def _at(time: str) -> dict:
    return {"type": "time", "from": time, "to": time}


PRESETS = {
    "last-half-hour": {
        "name": "Last half hour",
        "idea": "If the Nasdaq is up on the day at 15:30, buy it for the last half hour; if down, "
                "short it. Market makers who sold options, and leveraged funds, have to trade in the "
                "direction of the day's move before the close.",
        "firms": "Follows the hedging of option market makers and leveraged funds. It is not known "
                 "to be any one firm's strategy.",
        "simplified": "None of the rules. The paper traded futures; this uses the QQQ fund.",
        "record": "Found in the Nasdaq-100 future's asset group from 1996 to 2020, mostly before costs.",
        "source": "Baltussen, Da, Lammers and Martens (2021), Hedging demand and market intraday momentum",
        "url": "https://academicweb.nd.edu/~zda/intramom.pdf",
        "tickers": [FUND], "timeframe": "1h",
        "strategy": {"side": "both", "entry": [
            {"type": "today", "op": "rises", "pct": 0, "since": "close"}, _at("15:30")],
            "exit": {"end_of_day": "close"}}},
    "opening-range": {
        "name": "Opening range",
        "idea": "Trade in the direction of the first 5 minutes, and get out if the price falls back "
                "through the other end of that range, or at the close.",
        "firms": "A day trader's classic. No large firm is known to rely on it.",
        "simplified": "The range uses the opening price and the 5-minute close, not the highest and "
                      "lowest price in between, and there is no profit target.",
        "record": "The paper reports large profits on QQQ from 2016 to 2023. Two later replications "
                  "found nothing left after costs or on other years.",
        "source": "Zarattini and Aziz (2023), Can Day Trading Really Be Profitable?",
        "url": "https://papers.ssrn.com/abstract=4416622",
        "tickers": [FUND], "timeframe": "5m",
        "strategy": {"side": "both", "entry": [
            {"type": "today", "op": "rises", "pct": 0, "since": "open"}, _at("09:35")],
            "exit": {"when": [{"type": "opening", "op": "below", "n": 5, "unit": "minutes"}],
                     "end_of_day": "close"}}},
    "breakout": {
        "name": "Unusual move",
        "idea": "When the Nasdaq moves further from its opening price than it usually has by that "
                "time of day, go with the move until it is back in its usual range.",
        "firms": "Intraday trend following, a faster relative of what trend funds do. The rules come "
                 "from Concretum, a small research firm.",
        "simplified": "Checked every 5 minutes instead of every 30, without the volume-weighted "
                      "price as an extra stop, and without borrowing.",
        "record": "The paper reports 19.6% a year after costs on the S&P 500 fund from 2007 to 2024. "
                  "It did not test the Nasdaq.",
        "source": "Zarattini, Aziz and Barbon (2024), Beat the Market",
        "url": "https://alexandria.unisg.ch/server/api/core/bitstreams/a99aba00-f967-49b3-aceb-f544dc386e0b/content",
        "tickers": [FUND], "timeframe": "5m",
        "strategy": {"side": "both", "entry": [
            {"type": "range", "op": "above", "value": 1, "n": 14, "unit": "days"},
            {"type": "time", "from": "10:00", "to": "15:30"}],
            "exit": {"when": [{"type": "range", "op": "inside", "value": 1, "n": 14, "unit": "days"}],
                     "end_of_day": "close"}}},
    "relative-value": {
        "name": "Relative value",
        "idea": "When a big Nasdaq stock falls 1% more than the Nasdaq-100 in an hour, buy it for an "
                "hour; when it rises 1% more, short it. Bets on the gap closing, not on the market.",
        "firms": "Statistical arbitrage, the kind of trading D. E. Shaw and Renaissance are known "
                 "for. Their real models are secret and use far more information.",
        "simplified": "One signal and a fixed 1% gap, instead of ranking hundreds of stocks. The "
                      "money shown is for the stock alone; the verdict takes the Nasdaq's move out.",
        "record": "Profitable before costs from 1995 to 2007, and less so from 2002 as competition grew.",
        "source": "Khandani and Lo (2008), What Happened to the Quants in August 2007?",
        "url": "https://nber.org/system/files/working_papers/w14465/w14465.pdf",
        "tickers": LARGEST, "timeframe": "1h",
        "strategy": {"side": "both", "entry": [
            {"type": "versus", "op": "falls", "pct": 1, "n": 1, "unit": "hours"},
            {"type": "time", "from": "11:30", "to": "15:30"}],  # the first hour includes the night
            "exit": {"hold": {"n": 1, "unit": "hours"}, "end_of_day": "close"}}},
    "liquidity": {
        "name": "Liquidity provider",
        "idea": "When a big Nasdaq stock drops 0.5% more than the Nasdaq-100 in 5 minutes, buy from "
                "the people in a hurry to sell and get out 5 minutes later. The reverse for a jump.",
        "firms": "The nearest price-only relative of market making, the business of Citadel "
                 "Securities, Virtu and Jane Street.",
        "simplified": "Real market makers earn the gap between buying and selling prices, thousands "
                      "of times a day and in fractions of a second. This rule pays that gap instead.",
        "record": "Short-term reversals are a standard stand-in for market makers' earnings, which "
                  "shrank from 2002. An earlier search in this project found the pattern in 5-minute "
                  "prices, but smaller than the cost of trading it.",
        "source": "Khandani and Lo (2008), section 5.3",
        "url": "https://nber.org/system/files/working_papers/w14465/w14465.pdf",
        "tickers": LARGEST, "timeframe": "5m",
        "strategy": {"side": "both", "entry": [
            {"type": "versus", "op": "falls", "pct": 0.5, "n": 5, "unit": "minutes"},
            {"type": "time", "from": "09:40", "to": "15:50"}],  # the first bar includes the night
            "exit": {"hold": {"n": 5, "unit": "minutes"}, "end_of_day": "close"}}},
}

__all__ = ["FUND", "LARGEST", "PRESETS"]
