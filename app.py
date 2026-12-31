"""Test your own trading strategy: opens a page in your browser where you pick a stock, choose
rules and see whether they work.

    python app.py                # then use the page that opens; Ctrl+C here to stop
    python app.py --port 9000    # if 8765 is taken
    python app.py --no-browser   # only print the address

The top of the page looks for a Nasdaq options trade to make right now, and trades it with pretend
money once you confirm it. It is kept in options_log/ (not committed). Keep this program running while
such a trade is open: it is what sells at the stop. After python broker_setup.py, it uses your brokerage
sim account instead: that account's option prices, balance and orders.

Everything runs on this computer. Prices are downloaded from Yahoo Finance when you press Test.
No real money is involved: orders can only go to a sim account. Type SIM-REVERT, SIM-TREND or
SIM-GBM as the stock to practice without internet. Strategies you try are remembered in
strategy_log/ (not committed), because the verdict gets stricter the more you try, and because the
final test on the locked days can be taken only once.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import ssl
import threading
import time
import urllib.error
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ["BAR_MINUTES"] = "5"  # the page has its own choice of bar size, per test

from analysis.attempts import Attempts
from analysis.better import improve
from analysis.broker_desk import BrokerDesk
from analysis.demo_data import DEMOS
from analysis.options_desk import Desk, keep_watching
from analysis.verdict import (MIN_DAYS, MIN_TRADES, Group, Stock, load_stock, lock_bar,
                              make_group, test_strategy)
from trading.broker import Alpaca, BrokerError
from trading.nasdaq import FUND, LARGEST, PRESETS
from trading.rules import TIMEFRAMES, RuleError, _number, clean_strategy

HERE = Path(__file__).resolve().parent
PAGE = HERE / "dashboard" / "app.html"
LOG = HERE / "strategy_log" / "tests.json"
OPTIONS = HERE / "options_log"
SP500 = "SPY"  # a fund that holds the S&P 500; its daily prices here include dividends
MARKETS = {"sp500": SP500, "nasdaq": FUND}  # whose moves are taken out of trades before grading
MOST = 30      # stocks in one test
KEEP = 600  # seconds to reuse downloaded prices


class Tester:
    """Runs tests one at a time, remembering prices for a while and strategies for good."""

    def __init__(self, log=LOG, load=load_stock, n_paths: int = 1000):
        self.attempts, self.load, self.n_paths = Attempts(log), load, n_paths
        self.cache: dict[tuple, tuple[float, Stock]] = {}
        self.lock = threading.Lock()

    def stock(self, ticker: str, tf) -> Stock:
        old = self.cache.get((ticker, tf.key))
        if old and time.time() - old[0] < KEEP:
            return old[1]
        try:
            s = self.load(ticker, tf)
        except urllib.error.HTTPError as err:
            if err.code == 404:
                raise RuleError(f"Yahoo Finance does not know the stock symbol {ticker}.") from err
            raise RuleError(f"Yahoo Finance refused the download (error {err.code}). "
                            "Wait a minute and try again.") from err
        except urllib.error.URLError as err:
            if isinstance(err.reason, ssl.SSLCertVerificationError):
                raise RuleError("Python cannot check Yahoo's security certificate. On a Mac, open "
                                "Applications > Python and run Install Certificates.command.") from err
            raise RuleError("Could not reach Yahoo Finance. Check the internet connection, or "
                            "use SIM-REVERT as the stock to practice offline.") from err
        except TimeoutError as err:
            raise RuleError("Yahoo Finance took too long to answer. Try again.") from err
        self.cache[(ticker, tf.key)] = (time.time(), s)
        return s

    def stocks(self, tickers: list[str], tf) -> tuple[Stock | Group, list[dict]]:
        """(what to test, which stocks had to be left out and why)."""
        if len(tickers) == 1:
            return self.stock(tickers[0], tf), []
        with ThreadPoolExecutor(4) as pool:  # a few downloads at a time, to be polite to Yahoo
            return make_group(list(pool.map(lambda t: self.stock(t, tf), tickers)))

    def sp500(self, ticker: str, tf) -> tuple[Stock | None, str]:
        """(prices of the S&P 500 fund, why there are none). A test still runs without them."""
        if ticker in DEMOS:
            return None, f"{ticker} is made up, so there is no real S&P 500 to compare it with."
        try:
            return self.stock(SP500, tf), ""
        except RuleError as err:
            return None, f"The S&P 500 comparison is missing. {err}"

    def test(self, ask: dict) -> dict:
        tickers = list(dict.fromkeys(re.split(r"[\s,;]+", str(ask.get("ticker", "")).strip().upper())))
        for t in tickers:
            if not re.fullmatch(r"[A-Z0-9.^=-]{1,15}", t):
                raise RuleError("Enter a stock symbol, such as AAPL, or several with commas between.")
        if len(tickers) > MOST:
            raise RuleError(f"Test at most {MOST} stocks at once.")
        if len(tickers) > 1 and set(tickers) & set(DEMOS):
            raise RuleError("The SIM- practice stocks can only be tested one at a time.")
        if ask.get("timeframe") not in TIMEFRAMES:
            raise RuleError("Choose a price bar size.")
        tf = TIMEFRAMES[ask["timeframe"]]
        cost = _number(ask.get("cost"), "Trading cost", 0, 10)
        strategy = clean_strategy(ask.get("strategy"), tf)
        final = ask.get("final") is True
        market = ask.get("market") or "sp500"
        if market not in MARKETS:
            raise RuleError("Choose which market to grade against.")
        with self.lock:
            stock, left_out = self.stocks(tickers, tf)
            tickers = [s.name for s in stock.members]
            ticker = tickers[0]
            # Practice stocks never get new days, so their final test can be repeated.
            seen = {t: None if t in DEMOS else self.attempts.last_final(t, tf.key) for t in tickers}
            # The final test needs days that are new for every stock. Practice stops before the
            # locked days of any stock.
            ticker_seen = max(tickers, key=lambda t: seen[t] or "")
            seen_to = seen[ticker_seen]
            cut = lock_bar(stock, seen_to)
            practice = lock_bar(stock, None if None in seen.values() else min(seen.values()))
            days = len(set(stock.dates[cut:]))
            fund, no_fund = self.sp500(ticker, tf)
            # Not left out quietly if missing: that would grade the same rules another way.
            bench = self.stock(FUND, tf) if market == "nasdaq" and ticker not in DEMOS else None
            if final:
                if days < MIN_DAYS:
                    raise RuleError(self.closed(ticker_seen, seen_to, days))
                tries = self.attempts.looks(tickers, tf.key, strategy, stock.dates[cut], market)
                result = test_strategy(stock, strategy, cost, tries, self.n_paths, start=cut,
                                       sp500=fund, benchmark=bench)
            else:
                tries = self.attempts.tries(tickers, tf.key, strategy, market)
                result = test_strategy(stock.before(practice), strategy, cost, tries, self.n_paths,
                                       sp500=fund, benchmark=bench)
                hint = result["suggestion"] or {}
                result["improve"] = improve(stock.before(practice), strategy, cost,
                                            result["verdict"]["needed"], hint.get("change"),
                                            result["luck"]["spread"], bench or fund)
                if ticker in DEMOS:
                    result["improve"]["longer"] = None  # they have no hourly or daily prices
                result["final"] = {
                    "open": days >= MIN_DAYS, "days": days, "once": ticker not in DEMOS,
                    "start": stock.dates[cut] if days else None,
                    "need": MIN_TRADES, "why": self.closed(ticker_seen, seen_to, days),
                    "expect": round(result["trades"]["n"] * days / result["days"]),
                    "others": self.attempts.looks(tickers, tf.key, strategy, stock.dates[cut], market) - 1
                    if days else 0}
            result["left_out"], result["market"] = left_out, market
            if result["money"]["sp500"] is None:
                result["no_sp500"] = no_fund or (f"The S&P 500 has no prices at the same times as {stock.name}, "
                                                 "so they cannot be compared.")
            self.attempts.add(result)
        return result

    @staticmethod
    def closed(ticker: str, seen_to: str | None, days: int) -> str:
        if seen_to is None:
            return f"There are only {days} locked days for {ticker}. A final test needs {MIN_DAYS}."
        return (f"The final test for {ticker} at this price history was already taken, on prices up "
                f"to {seen_to}. Another one opens after {MIN_DAYS} new trading days; so far there "
                f"{'has' if days == 1 else 'have'} been {days}.")


def tidy(x):
    """JSON has no NaN or infinity."""
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def handler(tester: Tester, desk: Desk):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(tidy(body)).encode()
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def local(self) -> bool:
            """Refuse requests that another web site made the browser send here."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            origin = self.headers.get("Origin")
            ok = host in ("127.0.0.1", "localhost") and (
                origin is None or origin == f"http://{self.headers.get('Host')}")
            if not ok:
                self.reply(403, {"error": "Open this page at the address app.py printed."})
            return ok

        def do_GET(self):
            if not self.local():
                return
            if self.path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html")
            elif self.path == "/api/nasdaq":
                self.reply(200, {"fund": FUND, "largest": LARGEST, "presets": list(PRESETS.values())})
            elif self.path == "/api/options":
                try:
                    self.reply(200, desk.status())
                except BrokerError as err:
                    self.reply(400, {"error": str(err)})
            elif self.path == "/api/history":
                self.reply(200, tester.attempts.items[::-1])
            else:
                self.reply(404, {"error": "Not found."})

        def do_POST(self):
            if not self.local():
                return
            actions = {"/api/test": tester.test,
                       "/api/options/find": lambda a: desk.find(a.get("risk"), a.get("start")),
                       "/api/options/confirm": lambda a: desk.confirm(a.get("id")),
                       "/api/options/close": lambda a: desk.close(a.get("id"))}
            if self.path not in actions:
                return self.reply(404, {"error": "Not found."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if size > 100_000:
                    return self.reply(413, {"error": "That strategy is too long."})
                ask = json.loads(self.rfile.read(size))
                if not isinstance(ask, dict):
                    raise ValueError
            except ValueError:
                return self.reply(400, {"error": "The request was not readable."})
            try:
                self.reply(200, actions[self.path](ask))
            except RuleError as err:
                self.reply(400, {"error": str(err)})
            except BrokerError as err:
                self.reply(400, {"error": str(err)})
            except urllib.error.URLError:
                self.reply(400, {"error": "Could not reach Yahoo Finance. Check the internet connection "
                                          "and try again. Nothing was bought or sold."})
            except Exception as err:  # keep the page alive; details go to the terminal
                self.log_error("%r", err)
                import traceback
                traceback.print_exc()
                self.reply(500, {"error": f"Something went wrong: {err}. "
                                          "Details are in the terminal window."})

        def log_request(self, *args):
            pass

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)
    try:
        broker = Alpaca.from_file()
    except BrokerError as err:
        ap.error(str(err))
    desk = BrokerDesk(OPTIONS, broker) if broker else Desk(OPTIONS)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(Tester(), desk))
    except OSError:
        ap.error(f"port {args.port} is in use; is app.py already running? "
                 f"Otherwise try --port {args.port + 1}")
    url = f"http://localhost:{args.port}/"
    print(f"Options desk: {f'{broker.name} (sim, no real money)' if broker else 'its own pretend account'}")
    print(f"Strategy tester running at {url}\nPress Ctrl+C to stop.")
    threading.Thread(target=keep_watching, args=(desk,), daemon=True).start()
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
