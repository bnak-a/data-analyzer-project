"""Trade a short-timeframe strategy with PRETEND money on live 5-minute prices.

    python paper_trade.py --ticker AAPL NVDA             # run during market hours; Ctrl+C to stop
    python paper_trade.py --ticker AAPL --replay 5       # practice on the last 5 days, any time
    python paper_trade.py --ticker AAPL --bar-minutes 10 # 10-minute bars, separate account
    python paper_trade.py --report                       # results so far

Each start fits the strategy to the stock's last 60 days and refines it on simulated paths.
Then, whenever a 5-minute bar completes (or 10, with --bar-minutes 10), it decides to hold the stock or cash and fills at
the next price it sees. Everything is in cash before the close. No broker is involved and no
real order can be placed.

Live results are kept in paper_log/ and continue from one run to the next.
"""

from bar_size import add_bar_option, choose_bar_size

choose_bar_size()  # must run before the project imports below

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from analysis.paper import Account, make_plan, read_quote, replay
from simulation import BAR_MINUTES, fetch_chart, parse_chart, to_bars
from trading import INTRADAY

LOG = Path(__file__).resolve().parent / "paper_log"


def load_account(log: Path, ticker: str, cash: float, cost_bps: float) -> Account:
    path = log / f"{ticker}.json"
    if path.exists():
        return Account(**json.loads(path.read_text()))
    return Account.new(ticker, cash, cost_bps)


def save_account(log: Path, acc: Account) -> None:
    log.mkdir(parents=True, exist_ok=True)
    tmp = log / f"{acc.ticker}.tmp"
    tmp.write_text(json.dumps(asdict(acc)))
    tmp.replace(log / f"{acc.ticker}.json")  # never leaves a half-written file behind
    if acc.trades:
        pd.DataFrame(acc.trades).to_csv(log / f"{acc.ticker}_trades.csv", index=False)


def describe(ticker, plan) -> str:
    s = ", ".join(f"{k}={v}" for k, v in plan.params.items())
    verdict = ("simulations expect a profit after costs" if plan.trade else
               "simulations do NOT expect a profit after costs, trading anyway as a test")
    return (f"{ticker}: {plan.strategy} ({s})\n   expected {plan.sim_net_bps:+.1f} bp per trade "
            f"(t = {plan.sim_t:.1f}): {verdict}")


def print_report(accounts) -> None:
    print(f"\n{'stock':<8}{'bars':>6}{'trades':>8}{'right':>8}{'avg/trade':>11}{'profit':>11}"
          f"{'alpha t':>9}")
    for a in accounts:
        s = a.scorecard()
        right = f"{s['win_rate']:.0%}" if s["trades"] else "-"
        avg = f"{s['avg_net_bps']:+.1f} bp" if s["trades"] else "-"
        t = f"{s['alpha_t']:+.2f}" if s["alpha_t"] == s["alpha_t"] else "-"
        print(f"{s['ticker']:<8}{s['bars']:>6}{s['trades']:>8}{right:>8}{avg:>11}"
              f"{s['profit']:>+11.2f}{t:>9}")
    n = sum(len(a.trades) for a in accounts)
    print("Pretend money, after costs." + ("" if n >= 100 else
          f" {n} trades is too few to judge the strategy; aim for at least 100."))


def live(accounts, strategy: str, log: Path, poll: float) -> None:
    plans = {}
    for acc in accounts:
        chart = fetch_chart(acc.ticker)
        q = read_quote(chart)
        now = pd.Timestamp.now(tz=chart["meta"].get("exchangeTimezoneName", "America/New_York")
                               ).tz_localize(None)
        if now >= q.close:
            print("The market is closed. Run this during market hours (9:30 to 16:00 New York "
                  "time), or practice with --replay 5.")
            return
        if q.open - now > pd.Timedelta(hours=2):
            print(f"The market next opens {q.open:%a %b %d at %H:%M} New York time. "
                  "Start this again shortly before then.")
            return
        history = to_bars(parse_chart(chart))
        plans[acc.ticker] = make_plan(history[history.index < q.open], strategy, acc.cost_bps)
        print(describe(acc.ticker, plans[acc.ticker]))
        wait = (q.open - now).total_seconds()
        # Start with the next bar to complete. Signals from before the program was running
        # could not have been traded.
        if len(q.bars):
            acc.last_bar = max(acc.last_bar, str(q.bars.index[-1]))
    if wait > 0:
        print(f"Waiting {wait / 60:.0f} minutes for the market to open.")
        time.sleep(wait)
    print(f"Trading pretend money. Checking every {BAR_MINUTES} minutes. Ctrl+C stops it; results are saved after every bar.\n")

    done = set()
    # Stop 20 minutes after the bell even if the feed never sends a closing bar.
    stop_at = time.time() + (q.close - now).total_seconds() - max(wait, 0) + 20 * 60
    while len(done) < len(accounts) and time.time() < stop_at:
        for acc in accounts:
            if acc.ticker in done:
                continue
            try:
                q = read_quote(fetch_chart(acc.ticker, period="5d"))
            except (OSError, ValueError, KeyError) as err:
                print(f"{acc.ticker}: price feed problem, will retry ({err})")
                continue
            if q.time < q.open or q.bars.empty:
                continue
            # A position left open by an earlier day's run is closed at the first price.
            if acc.entry and acc.entry["time"][:10] < str(q.time)[:10]:
                acc.rebalance(0.0, q.price, q.time)
                print(f"{q.time:%H:%M:%S}  {acc.ticker:<6} SELL  {q.price:.2f}  "
                      "(left over from an earlier day)")
                save_account(log, acc)
            if q.bars.index[-1] >= q.close:  # closing bar: too late to trade
                done.add(acc.ticker)
                continue
            if q.bars.index[-1] < q.open or str(q.bars.index[-1]) <= acc.last_bar:
                continue
            action = acc.on_bar(q.bars, plans[acc.ticker], q.price, q.time, q.close_tod)
            save_account(log, acc)
            held = "in stock" if acc.shares else "in cash"
            print(f"{q.time:%H:%M:%S}  {acc.ticker:<6} {action or 'hold':<5} {q.price:.2f}  "
                  f"{held:<9} account ${acc.equity(q.price):,.2f}")
        if len(done) < len(accounts):
            time.sleep(poll)
    print("\nThe market has closed.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticker", nargs="+", default=[], help="Yahoo tickers")
    ap.add_argument("--strategy", choices=["auto", *INTRADAY], default="auto")
    ap.add_argument("--replay", type=int, metavar="DAYS", help="practice on the last DAYS days")
    ap.add_argument("--report", action="store_true", help="show live results so far")
    ap.add_argument("--cash", type=float, default=10_000.0, help="pretend dollars per stock")
    ap.add_argument("--cost-bps", type=float, default=1.0, help="cost per buy or sell")
    ap.add_argument("--poll", type=float, default=20.0, help="seconds between price checks")
    ap.add_argument("--log", type=Path, default=LOG)
    add_bar_option(ap)
    a = ap.parse_args(argv)
    if a.bar_minutes != BAR_MINUTES:
        ap.error("--bar-minutes must be given on the command line")
    if BAR_MINUTES != 5:  # separate accounts, so the two bar sizes can be compared
        a.log = a.log / f"{BAR_MINUTES}min"
    if a.report:
        files = sorted(a.log.glob("*.json"))
        if not files:
            print("No live results yet.")
            return 0
        print_report([Account(**json.loads(f.read_text())) for f in files])
        return 0
    if not a.ticker:
        ap.error("give at least one --ticker (or --report)")
    if a.replay is not None and not 1 <= a.replay <= 30:
        ap.error("--replay must be 1 to 30 days, so enough history is left to fit on")
    if a.poll < 5:
        ap.error("--poll must be at least 5 seconds")
    tickers = list(dict.fromkeys(t.upper() for t in a.ticker))

    if a.replay:  # practice runs never touch the live log
        accounts = [Account.new(t, a.cash, a.cost_bps) for t in tickers]
        for acc in accounts:
            print(describe(acc.ticker, replay(fetch_chart(acc.ticker), acc, a.strategy, a.replay)))
        print_report(accounts)
        return 0

    accounts = [load_account(a.log, t, a.cash, a.cost_bps) for t in tickers]
    try:
        live(accounts, a.strategy, a.log, a.poll)
    except KeyboardInterrupt:
        print("\nStopped.")
    print_report(accounts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
