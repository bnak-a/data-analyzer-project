"""Trade "Unusual move" on QQQ shares in your brokerage SIM account (no real money).

    python trade_shares.py            only look: prints the signal every 5 minutes, sends nothing
    python trade_shares.py --trade    places the trades by itself until the session ends. No question per trade

Needs `python broker_setup.py` first. Keep it running while a trade is open: it is what closes the trade. A stop order 2%
away waits at the broker in case it does not. The strategy is not proven: see docs/nasdaq_options.md.
"""

import argparse
import fcntl
import time

from analysis.share_desk import ShareDesk
from app import OPTIONS
from trading.broker import Alpaca, BrokerError


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trade", action="store_true", help="place sim trades without asking about each one")
    ap.add_argument("--minutes", type=float, default=1e9, help="stop after this long, also with a trade open")
    a = ap.parse_args()
    broker = Alpaca.from_file()
    if not broker:
        raise SystemExit("Run python broker_setup.py first.")
    desk = ShareDesk(OPTIONS, broker)
    OPTIONS.mkdir(parents=True, exist_ok=True)
    lock = open(OPTIONS / "shares.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # two of these would trade the same account twice
    except OSError:
        raise SystemExit("It is already running.") from None
    say = lambda *x: print(f"{desk.now():%H:%M:%S}", *x, flush=True)
    end, before = time.time() + 60 * a.minutes, None
    say("placing sim trades" if a.trade else "looking only", "| trade open:", desk.book["trade"])
    while time.time() < end:
        try:
            s = desk.look() if a.trade else desk.signal() if broker.is_open() else None
            if s:
                say("QQQ", broker.spot("QQQ"), "signal", {1: "up", -1: "down", 0: "none"}[s["sign"]], s["state"])
            t = desk.book["trade"] or (desk.book["closed"] or [None])[-1]
            show = t and {k: v for k, v in t.items() if k not in ("order", "guard", "off", "orders")} | {
                "stop at broker": bool(t.get("guard"))}
            if show != before:
                before = show
                say("TRADE", show)
        except (BrokerError, OSError, ValueError, KeyError) as err:
            say("error", repr(err))
        time.sleep(5)


if __name__ == "__main__":
    main()
