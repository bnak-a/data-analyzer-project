"""Build the per-stock strategy effectiveness dashboard (dashboard/index.html).

    python dashboard_cli.py                         # synthetic SIM-... demo series
    python dashboard_cli.py --ticker AAPL MSFT      # last 60 days of Yahoo data, 5-minute bars
    python dashboard_cli.py --csv prices.csv:XYZ    # your own file (Datetime, Close columns)
    python dashboard_cli.py --strategies reversion --paths 500 --cost-bps 2

    python dashboard_cli.py --ticker AAPL --bar-minutes 10   # 10-minute bars

Open dashboard/index.html in a browser. Raw numbers go to dashboard/results.json. With
10-minute bars the files are index_10min.html and results_10min.json.
"""

from bar_size import add_bar_option, choose_bar_size

choose_bar_size()  # must run before the project imports below

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

# Each worker process does its own math; extra BLAS threads only make them fight for cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd

from analysis import demo_prices, evaluate_stock
from analysis.demo_data import DEMOS
from analysis.pipeline import GRIDS
from simulation import BAR_MINUTES, fetch_prices, load_prices_csv, to_bars

HERE = Path(__file__).resolve().parent
SUFFIX = "" if BAR_MINUTES == 5 else f"_{BAR_MINUTES}min"


def print_pooled(reports) -> None:
    """Every stock's unseen-bar result per strategy taken together. One stock has only a
    handful of trades; stocks also move together, so the t statistic is over daily averages."""
    print(f"\nUnseen bars, all stocks together\n{'strategy':<14}{'trades':>7}{'right':>7}"
          f"{'net/trade':>11}{'daily net':>11}{'t':>7}")
    for strat in dict.fromkeys(r["strategy"] for r in reports):
        tr = [r["trades"] for r in reports if r["strategy"] == strat]
        n = sum(t["n"] for t in tr)
        daily = 1e4 * pd.DataFrame([t["daily_net"] for t in tr]).mean()
        if n == 0 or len(daily) < 2 or daily.std() == 0:
            continue
        right = sum(t["n"] * t["win_rate"] for t in tr if t["n"]) / n
        net = sum(t["n"] * t["net_bps"] for t in tr if t["n"]) / n
        print(f"{strat:<14}{n:>7}{right:>7.0%}{net:>+8.1f} bp{daily.mean():>+8.1f} bp"
              f"{daily.mean() / (daily.std() / len(daily) ** 0.5):>+7.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ticker", nargs="*", default=[], help="Yahoo tickers (downloaded with the standard library)")
    ap.add_argument("--csv", nargs="*", default=[], help="path[:NAME] of a price CSV")
    ap.add_argument("--demo", action="store_true", help="include the SIM-... demo series")
    ap.add_argument("--strategies", nargs="*", choices=list(GRIDS),
                    default=["reversion", "breakout", "momentum", "ma_crossover"])
    ap.add_argument("--paths", type=int, default=300)
    ap.add_argument("--null", choices=["history", "gbm"], default="history",
                    help="no-edge paths: shaped by the stock's history, or plain GBM")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cost-bps", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "dashboard" / f"index{SUFFIX}.html"))
    add_bar_option(ap)
    a = ap.parse_args(argv)
    if a.bar_minutes != BAR_MINUTES:
        ap.error("--bar-minutes must be given on the command line")

    series = []  # (name, bars, source)
    for t in a.ticker:
        series.append((t.upper(), to_bars(fetch_prices(t)), "Yahoo Finance"))
    for spec in a.csv:
        path, _, name = spec.partition(":")
        series.append((name or Path(path).stem, to_bars(load_prices_csv(path)), "CSV file"))
    if a.demo or not series:
        series += [(n, demo_prices(n, seed=a.seed), "Synthetic demo series") for n in DEMOS]

    reports = []
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = [(name, strat, pool.submit(evaluate_stock, name, bars, strat, n_paths=a.paths,
                                          cost_bps=a.cost_bps, seed=a.seed, source=source,
                                          null=a.null))
                for name, bars, source in series for strat in a.strategies]
        for name, strat, job in jobs:
            r = job.result()
            print(f"{name:<12} {strat:<14} {r['verdict']['label']:<14} alpha t {r['real']['alpha_t']:+.2f} "
                  f"({r['verdict']['alpha_t_percentile']:.0f}th pct of no-edge paths)")
            reports.append(r)

    print_pooled(reports)
    data = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "reports": reports}
    loop = HERE / "dashboard" / "improvement.json"  # written by improve_cli.py
    if loop.exists():
        data["improvement"] = json.loads(loop.read_text())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(f"results{SUFFIX}.json").write_text(json.dumps(data, default=float))
    html = (HERE / "dashboard" / "template.html").read_text()
    out.write_text(html.replace("/*DATA*/", json.dumps(data, default=float).replace("NaN", "null")))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
