"""The strategies the options desk runs on QQQ, the fund that holds the Nasdaq-100.

Each one only says when QQQ should rise (buy a call) or fall (buy a put) over the next hours or days.
analysis/options.py turns that into an option with a stop, a target and a size, and tests it.

They come from published rules, with the settings fixed before testing: five from trading/nasdaq.py's
round and the rest from a research round on 2026-12-31. docs/nasdaq_options.md has the results of every
strategy tried, including those left out here. None was tuned on QQQ, and none has been shown to
make money.
"""

from __future__ import annotations

from .nasdaq import FUND, PRESETS

VOL_INDEX = "^VXN"  # Cboe's index of how much movement Nasdaq-100 options are priced for
# Different strategies tested on Nasdaq prices so far: 7 in the first round, 20 in the second, 47
# modified versions in the third, and in the replay (research/replay) 82 rule changes and 3 ways of adjusting, on
# options and on shares. The
# best of many looks good by luck, so every verdict has to allow for all of them. Add to this when
# another is tried, even if it is not kept.
TRIED = 162
SHORT_DTE, SWING_DTE = 7, 30  # GUESS: calendar days to expiry for trades of a day or less, and longer
MOST_DAYS = 10                # GUESS: a bought option loses value daily, so never hold it longer


def _at(time: str) -> dict:
    return {"type": "time", "from": time, "to": time}


def _above(n: int) -> dict:
    return {"type": "average", "op": "above", "n": n, "unit": "days"}


def _preset(key: str, flaws: list[str]) -> dict:
    p = PRESETS[key]
    return {k: p[k] for k in ("name", "idea", "source", "url", "record", "timeframe", "strategy")} | {
        "flaws": flaws}


TESTERS = {
    "last-half-hour": _preset("last-half-hour", [
        "On QQQ shares it lost money even before costs.",
        "Half an hour is little time to earn back the option's buying and selling costs."]),
    "opening-range": _preset("opening-range", [
        "Later replications found nothing left after costs.",
        "Replayed on 2017 to 2026 it lost with options before 2024 and gained a little since. That can be luck."]),
    "breakout": _preset("breakout", [
        "Buys after a big move, when options have already become more expensive.",
        "On QQQ shares it gained in 8 of the 10 years to 2026, but too little to pay for buying and selling options."]),
    "first-hour": {
        "name": "First-hour trend",
        "idea": "Go with the direction of the first hour until the close. Large orders are spread over "
                "the day and may keep pushing the same way.",
        "source": "The Rogue Quant (blog, not peer reviewed), I found a one-hour edge in the S&P 500",
        "url": "https://roguequant.substack.com/p/i-found-a-one-hour-edge-in-the-s",
        "record": "The author reports that it stopped working after 2019 and was weak on the Nasdaq.",
        "timeframe": "1h",
        "strategy": {"side": "both", "entry": [
            _at("10:30"), {"type": "today", "op": "rises", "pct": 0, "since": "open"}],
            "exit": {"end_of_day": "close"}},
        "flaws": ["On QQQ shares one single day supplied over half of all the profit.",
                  "Trades almost every day, so costs add up quickly."]},
    "fade-open": {
        "name": "Fade a big opening move",
        "idea": "If QQQ is 1% or more away from yesterday's close at 10:30, bet on it coming back by the "
                "close. The opening may overreact to news from the night.",
        "source": "Grant, Wolf and Yu (2005), Intraday price reversals in the US stock index futures market",
        "url": "https://digitalcommons.montclair.edu/acctg-finance-facpubs/70",
        "record": "Found in US index futures from 1987 to 2002, but weak after costs.",
        "timeframe": "1h",
        "strategy": {"side": "both", "entry": [
            _at("10:30"), {"type": "today", "op": "falls", "pct": 1, "since": "close"}],
            "exit": {"end_of_day": "close"}},
        "flaws": ["Bets against strong days, which sometimes keep going.",
                  "Options are expensive right after a big move, and lose that extra value if it calms down."]},
    "overnight": {
        "name": "Overnight after a weak day",
        "idea": "If QQQ is down 0.5% or more at 15:30, buy a call and sell it at the next morning's open. "
                "Dealers left holding shares after heavy selling may be paid for it overnight.",
        "source": "Boyarchenko, Larsen and Whelan (2023), The Overnight Drift",
        "url": "https://libertystreeteconomics.newyorkfed.org/2021/05/the-overnight-drift-in-us-equity-returns",
        "record": "Found from 1998 to 2019. The authors' own 2026 update finds that it has mostly faded.",
        "timeframe": "1h",
        "strategy": {"side": "buy", "entry": [
            _at("15:30"), {"type": "today", "op": "falls", "pct": 0.5, "since": "close"}],
            "exit": {"hold": {"n": 1, "unit": "hours"}}},
        "flaws": ["No stop can act while the market is closed: a bad night can take most of the premium.",
                  "A full night of time value is lost on every trade."]},
    "rsi-dip": {
        "name": "Dip in an uptrend",
        "idea": "Buy after a sharp two-day drop while QQQ is above its 200-day average, and sell on the "
                "first bounce above the 5-day average.",
        "source": "Larry Connors' RSI(2) rules, as described by StockCharts",
        "url": "https://chartschool.stockcharts.com/table-of-contents/trading-strategies-and-models/trading-strategies/rsi-2",
        "record": "A popular book rule, not peer reviewed. Reviewers call the book's evidence inconclusive.",
        "timeframe": "1d",
        "strategy": {"side": "buy", "entry": [
            {"type": "rsi", "op": "below", "value": 5, "bars": 2}, _above(200)],
            "exit": {"when": [_above(5)]}},
        "flaws": ["Only about 4 trades a year, so it would take decades to judge.",
                  "A dip that turns into a crash runs straight to the stop, or past it overnight."]},
    "double-7": {
        "name": "Seven-day low",
        "idea": "Buy at a 7-day low while QQQ is above its 200-day average, and sell at a 7-day high.",
        "source": "Larry Connors, Short Term Trading Strategies That Work",
        "url": "https://c.mql5.com/forextsd/forum/56/sttstw_chap10.pdf",
        "record": "The book reports 79% winners without costs. Not peer reviewed.",
        "timeframe": "1d",
        "strategy": {"side": "buy", "entry": [
            {"type": "extreme", "op": "low", "n": 7, "unit": "days"}, _above(200)],
            "exit": {"when": [{"type": "extreme", "op": "high", "n": 7, "unit": "days"}]}},
        "flaws": ["Many small wins hide rare large losses.",
                  "On QQQ shares it did worse than simply holding over the same days."]},
    "daily-reversal": {
        "name": "Bet against yesterday",
        "idea": "Buy a call after a down day and a put after an up day, for one day. Heavy trading of index "
                "funds may push the index too far.",
        "source": "Baltussen, van Bekkum and Da (2019), Indexing and Stock Market Serial Dependence",
        "url": "https://academicweb.nd.edu/~zda/Indexing.pdf",
        "record": "Peer reviewed. The authors warn that it may not survive trading costs.",
        "timeframe": "1d",
        "strategy": {"side": "both", "entry": [
            {"type": "change", "op": "falls", "pct": 0, "n": 1, "unit": "days"}],
            "exit": {"hold": {"n": 1, "unit": "days"}}},
        "flaws": ["On QQQ shares it lost money before costs.",
                  "Buys puts against the Nasdaq's long-run rise about half the time."]},
    "panic": {
        "name": "Panic rebound",
        "idea": "Buy after a down week with wild price swings, for 5 days. Few people dare to buy in a "
                "panic, so those who do may be paid more.",
        "source": "Nagel (2011), Evaporating Liquidity",
        "url": "https://www.nber.org/papers/w17653.pdf",
        "record": "The paper is about many single stocks. This applies its idea to the whole index.",
        "timeframe": "1d",
        "strategy": {"side": "buy", "entry": [
            {"type": "change", "op": "falls", "pct": 0, "n": 5, "unit": "days"},
            {"type": "swings", "op": "above", "value": 1.5, "n": 20, "unit": "days"}],
            "exit": {"hold": {"n": 5, "unit": "days"}}},
        "flaws": ["Options cost the most in a panic. If fear fades, the call can lose value even as QQQ rises.",
                  "About 3 trades a year, bunched in a few crises."]},
    "new-high": {
        "name": "50-day high",
        "idea": "Buy at a new 50-day high and hold for 10 days. A break above a range may draw in buyers.",
        "source": "Brock, Lakonishok and LeBaron (1992), Simple Technical Trading Rules",
        "url": "https://econpapers.repec.org/RePEc:bla:jfinan:v:47:y:1992:i:5:p:1731-64",
        "record": "Worked on the Dow until 1986. A recheck found nothing left from 1987 to 1996.",
        "timeframe": "1d",
        "strategy": {"side": "buy", "entry": [
            {"type": "extreme", "op": "high", "n": 50, "unit": "days"}],
            "exit": {"hold": {"n": 10, "unit": "days"}}},
        "flaws": ["New highs often come late in a rally.",
                  "Ten days of time value is lost if QQQ only drifts sideways."]},
}


TESTERS["put-spread"] = {
    "name": "Uptrend put spread",
    "idea": "While QQQ is above its 200-day average, sell a put below the price and buy a cheaper one further "
            "down. You keep the money received unless QQQ falls clearly. The second put caps the loss.",
    "source": "Follows the idea of Cboe's PutWrite index: option buyers tend to overpay for protection",
    "url": "https://www.cboe.com/insights/posts/white-paper-shows-volatility-risk-premium-facilitated-higher-risk-adjusted-returns-for-put-index",
    "record": "The index, on the S&P 500 and without the second put, swung less than shares from 1986 to 2018. "
              "Our version just missed its one test on unseen prices (2001 to 2006).",
    "timeframe": "1d",
    "strategy": {"side": "buy", "entry": [_above(200)], "exit": {"hold": {"n": 15, "unit": "days"}}},
    "execute": "sell the higher put and buy the lower one in one order, hold 15 trading days, then buy it back. "
               "No stop: the lower put is the limit on the loss",
    # Sold as a pair. Distances below the price are in expected moves to expiry.
    "spread": {"otm": 0.5, "width": 1.0}, "max_days": 15,
    # The entry holds for months, so the day to start is arbitrary and it may start on any of them.
    "any_day": True,
    "trial": True,  # Brennan chose on 2026-12-31 to try it with pretend money. Never call it proven from past prices
    "flaws": ["Most of its past profit came from the market rising. Random dates did almost as well.",
              "Many small wins and a few big losses: the worst trade lost all the money at risk.",
              "A sold put can be exercised early by its buyer, which a pretend account does not show."]}


def most_days(key: str) -> int:
    """Trading days after which the trade is closed whatever happens."""
    return TESTERS[key].get("max_days", MOST_DAYS)


def expiry_days(key: str) -> int:
    """Calendar days to expiry when the option is bought."""
    return SWING_DTE if TESTERS[key]["timeframe"] == "1d" else SHORT_DTE


__all__ = ["FUND", "MOST_DAYS", "TESTERS", "TRIED", "VOL_INDEX", "expiry_days", "most_days"]
