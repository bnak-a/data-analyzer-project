"""Build the per-stock strategy effectiveness dashboard (dashboard/index.html).

    python dashboard_cli.py                         # synthetic SIM-... demo series
    python dashboard_cli.py --ticker AAPL MSFT      # last 60 days of Yahoo 5-min data -> 10-min bars
    python dashboard_cli.py --csv prices.csv:XYZ    # your own file (Datetime, Close columns)
    python dashboard_cli.py --strategies momentum --paths 500 --cost-bps 2

Open dashboard/index.html in a browser. Raw numbers go to dashboard/results.json.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from analysis import demo_prices, evaluate_stock
from analysis.demo_data import DEMOS
from simulation import fetch_prices, load_prices_csv, to_bars

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticker", nargs="*", default=[], help="Yahoo tickers (needs yfinance)")
    ap.add_argument("--csv", nargs="*", default=[], help="path[:NAME] of a price CSV")
    ap.add_argument("--demo", action="store_true", help="include the SIM-... demo series")
    ap.add_argument("--strategies", nargs="*", default=["momentum", "ma_crossover"])
    ap.add_argument("--paths", type=int, default=300)
    ap.add_argument("--cost-bps", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "dashboard" / "index.html"))
    a = ap.parse_args(argv)

    series = []  # (name, bars, source)
    for t in a.ticker:
        series.append((t.upper(), to_bars(fetch_prices(t)), "Yahoo Finance"))
    for spec in a.csv:
        path, _, name = spec.partition(":")
        series.append((name or Path(path).stem, to_bars(load_prices_csv(path)), "CSV file"))
    if a.demo or not series:
        series += [(n, demo_prices(n, seed=a.seed), "Synthetic demo series") for n in DEMOS]

    reports = []
    for name, bars, source in series:
        for strat in a.strategies:
            print(f"{name:<12} {strat:<14}", end=" ", flush=True)
            r = evaluate_stock(name, bars, strat, n_paths=a.paths, cost_bps=a.cost_bps,
                               seed=a.seed, source=source)
            print(f"{r['verdict']['label']:<14} alpha t {r['real']['alpha_t']:+.2f} "
                  f"({r['verdict']['alpha_t_percentile']:.0f}th pct of GBM paths)")
            reports.append(r)

    data = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "reports": reports}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name("results.json").write_text(json.dumps(data, indent=1, default=float))
    html = (HERE / "dashboard" / "template.html").read_text()
    out.write_text(html.replace("/*DATA*/", json.dumps(data, default=float).replace("NaN", "null")))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
