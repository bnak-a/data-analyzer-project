"""Refine the short-timeframe rules in rounds and test the best one on enough real trades.

    python improve_cli.py              # learn, simulate, refine, compare on the check period
    python improve_cli.py --volume     # the same with trading volume; keeps earlier results
    python improve_cli.py --exam       # then, once: the best rule on days kept untouched, if
                                       # one made money beyond luck in the check period

Prices come from Yahoo for the ~400 large US stocks in data/universe.txt and are cached in
data/raw/. Two time scales are run: 5-minute bars (60 days exist) and hourly bars (3 years
exist, so far more trades). See analysis/improve.py for the method.
"""

import argparse
import json
import os
import time
import urllib.error
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy import stats

from analysis.improve import (HOURLY_SPEC, INTRADAY_SPEC, TARGET_BPS, Rule, aligned, aligned_volume,
                              forecast_test, learn, period,
                              real_grade, real_panels, refine_on_history, refine_rule, window)
from simulation import BAR_MINUTES, fetch_chart, parse_chart

HERE = Path(__file__).resolve().parent
OUT = HERE / "dashboard" / "improvement.json"
CACHE = HERE / "data" / "raw"
SPECS = {"5-minute": (INTRADAY_SPEC, "5m", "60d"), "hourly": (HOURLY_SPEC, "1h", "730d")}
SPLIT = (0.5, 0.7)  # GUESS: learn on the first half, check on the next 20%, exam on the rest
COST = {"raw": 2.0, "relative": 4.0}  # GUESS: bp per round trip; a hedged pair trades twice
# Stocks whose latest days were already looked at while building the first version. They are
# left out of the 5-minute exam.
SEEN = "AAPL NVDA SPY TSLA QQQ MSFT AMZN META GOOGL AMD JPM IWM".split()
EXAM_T = stats.norm.ppf(1 - 0.05 / len(SPECS))  # one exam per time scale


def load(ticker: str, interval: str, span: str) -> dict | None:
    """Cached chart, or None if Yahoo has no usable history under that name."""
    path = CACHE / f"{ticker}_{interval}.json"
    if not path.exists():
        for attempt in range(3):
            try:
                chart = fetch_chart(ticker, span, interval)
                break
            except urllib.error.HTTPError as err:
                if err.code == 404:
                    chart = {}
                    break
                if attempt == 2:
                    raise
            except OSError:
                if attempt == 2:
                    raise
            time.sleep(2 * (attempt + 1))
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(chart))
    chart = json.loads(path.read_text())
    return chart if chart.get("timestamp") else None


def prepare(scale: str, volume: bool = False):
    """Real panels plus the bar numbers where the check and exam periods start."""
    spec, interval, span = SPECS[scale]
    tickers = (HERE / "data" / "universe.txt").read_text().split()
    with ThreadPoolExecutor(4) as pool:
        charts = dict(zip(tickers, pool.map(lambda t: load(t, interval, span), tickers)))
    # Drop names without a full history: recent listings, renamed or delisted companies.
    full = max(len(c["timestamp"]) for c in charts.values() if c)
    charts = {t: c for t, c in charts.items() if c and len(c["timestamp"]) > 0.95 * full}
    C, F, slots, new_day = aligned({t: parse_chart(c, interval) for t, c in charts.items()},
                                   {t: parse_chart(c, interval, field="open")
                                    for t, c in charts.items()}, spec)
    starts = np.flatnonzero(new_day)
    if scale == "hourly":  # leave the 5-minute period out, so the two exams share no days
        stop = starts[-60]
        C, F, slots, new_day = C[:stop], F[:stop], slots[:stop], new_day[:stop]
        starts = starts[:-60]
    cuts = [int(starts[int(f * len(starts))]) for f in SPLIT]
    panels = real_panels(C, F, slots, new_day, np.arange(len(C)) < cuts[0])
    names = list(C.columns)
    if volume:
        vols = {t: parse_chart(c, interval, field="volume") for t, c in charts.items()}
        rel = aligned_volume(vols, C, slots)
        # Yahoo is missing most 5-minute volumes for a few stocks. GUESS: over 20% is too many.
        ok = [(vols[t].reindex(C.index[: cuts[0]]).fillna(0) > 0).mean() > 0.8 for t in names]
        names = [t for t, k in zip(names, ok) if k]
        panels = {k: window(replace(p, volume=rel), 0, len(C), np.array(ok))
                  for k, p in panels.items()}
    rows = [i for i, t in enumerate(names) if scale == "hourly" or t not in SEEN]
    dates = [str(C.index[i])[:10] for i in (0, cuts[0] - 1, cuts[0], cuts[1] - 1, cuts[1], -1)]
    return panels, cuts, rows, dates


def as_json(g) -> dict:
    return {**asdict(g), "t": g.t, "needed": g.needed() if g.sd else None,
            "detectable": g.detectable(), "verdict": g.verdict()}


def run_one(job) -> dict:
    """One rule family at one time scale: refine it and grade it on the check period."""
    scale, variant, strategy, source, volume, seed = job
    spec = SPECS[scale][0]
    panels, cuts, _, _ = prepare(scale, volume)
    p, cost = panels[variant], COST[variant]
    out = {"scale": scale, "variant": variant, "strategy": strategy, "source": source,
           "volume": volume}
    past = window(p, 0, cuts[0])
    if source == "simulated":
        pat = learn(past.price, past.slots, past.new_day, spec, past.volume)
        r = refine_rule(pat.models, strategy, spec, cost, seed)
        rule = r["rule"]
        out |= {"pattern": {"coef": pat.coef.tolist(), "t": pat.t.tolist(), "p": pat.p_value,
                            "shrink": pat.shrink, "bars": pat.n},
                "sim": as_json(r["sim"]), "enough": r["enough"], "approved": r["approved"],
                "log": r["log"]}
    else:
        rule, out["log"] = refine_on_history(past, strategy, spec, cost)
    check = real_grade(period(p, *cuts), rule, spec, cost)
    return out | {"rule": asdict(rule), "text": rule.text(spec), "win_rate": check["win_rate"],
                  "check": as_json(check["excess"]), "check_net": as_json(check["net"])}


def run_forecasts(job) -> list[dict]:
    scale, volume = job
    spec = SPECS[scale][0]
    panels, cuts, _, _ = prepare(scale, volume)
    market = np.diff(np.log(panels["raw"].price), axis=1, prepend=np.log(100.0)).mean(axis=0)
    market[0] = 0.0
    holds = (1, 3, 6) if scale == "hourly" else (1, 6, 24)
    return [{"scale": scale, "variant": v, "volume": volume} | forecast_test(panels[v], market, spec, COST[v], h, *cuts)
            for v in COST for h in holds]


def show(rows, key) -> None:
    for r in rows:
        g = r[key]
        print(f"{r['scale']:<9}{r['variant']:<9}{r['strategy']:<10}{r['source']:<10}"
              f"{g['n']:>7}{g['mean']:>+8.1f}{g['t']:>+7.2f}  {g['verdict']:<15}{r['text']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exam", action="store_true", help="grade the best rules on untouched days, once")
    ap.add_argument("--volume", action="store_true", help="give the rules trading volume too")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if BAR_MINUTES != 5:
        ap.error("this tool uses 5-minute and hourly bars only")
    if a.exam:
        return exam(a.out, ap)

    if a.out.exists() and "exam" in json.loads(a.out.read_text()):
        print("Note: the exam days have already been used. Any rule found now needs new days "
              "(paper_trade.py) for a fair test.\n")
    prepared = {s: prepare(s) for s in SPECS}  # also fills the price cache once
    jobs = [(s, v, st, src, a.volume, a.seed) for s in SPECS for v in COST
            for st in ("reversion", "breakout") for src in ("simulated", "history")]
    with ProcessPoolExecutor(a.jobs) as pool:
        forecasts = pool.map(run_forecasts, [(s, a.volume) for s in SPECS])
        rows = list(pool.map(run_one, jobs))
        forecasts = [f for fs in forecasts for f in fs]
    print("Simulated trades (bp per trade after costs)\n")
    print(f"{'scale':<9}{'prices':<9}{'rule':<10}{'':<10}{'trades':>7}{'mean':>8}{'t':>7}")
    show([r for r in rows if "sim" in r], "sim")
    print("\nReal check period, profit beyond the market's move\n")
    show(rows, "check")
    print("\nForecast version, real check period, bp per trade BEFORE costs\n")
    print(f"{'scale':<9}{'prices':<9}{'hold':>8}{'called up':>11}{'made':>7}{'t':>6}"
          f"{'beats cost':>12}{'made':>7}{'t':>6}{'cost':>6}")
    for f in forecasts:
        u, c = f["positive"], f["beats_cost"]
        print(f"{f['scale']:<9}{f['variant']:<9}{f['hold']:>4} min{u['n']:>11}{u['gross']:>+7.2f}"
              f"{u['t']:>+6.1f}{c['n']:>12}{c['gross']:>+7.2f}{c['t']:>+6.1f}{f['cost']:>6.0f}")
    # Every version tried so far competes for the one exam, so earlier ones are kept.
    old = json.loads(a.out.read_text()) if a.out.exists() else {}
    dates = {s: prepared[s][3] for s in SPECS}
    if old.get("dates") == dates:
        other = lambda key: [r for r in old.get(key, []) if r.get("volume", False) != a.volume]
        rows, forecasts = other("versions") + rows, other("forecasts") + forecasts
    picks = {}
    for s in SPECS:
        i = max((i for i, r in enumerate(rows) if r["scale"] == s), key=lambda i: rows[i]["check"]["t"])
        if rows[i]["check"]["verdict"] == "makes money":
            picks[s] = i
    data = {"target_bps": TARGET_BPS, "dates": dates,
            "versions": rows, "forecasts": forecasts,
            "picks": picks}
    if "exam" in old:
        data["exam_already_used_by"] = old.get("exam_already_used_by", old["exam"])
    a.out.write_text(json.dumps(data, indent=1))
    print("\nChosen for the exam:" if picks else "\nNo version made money beyond luck in the check "
          "period, so none goes to the exam and those days stay unused.")
    for s, i in picks.items():
        print(f"  {s}: {rows[i]['text']} ({rows[i]['variant']} prices)")
    return 0


def exam(path: Path, ap) -> int:
    if not path.exists():
        ap.error("run without --exam first")
    data = json.loads(path.read_text())
    if "exam" in data or "exam_already_used_by" in data:
        ap.error("the exam days were already used once; testing again on them would not be fair")
    other = path.parent / "daytime.json"  # daytime_cli.py keeps the same hourly days
    if other.exists() and {"exam", "exam_already_used_by"} & set(json.loads(other.read_text())):
        ap.error("daytime_cli.py already used the hourly exam days")
    if not data["picks"]:
        ap.error("no version made money beyond luck in the check period, so there is nothing to test")
    data["exam"] = {}
    for scale, i in data["picks"].items():
        v = data["versions"][i]
        spec, cost = SPECS[scale][0], COST[v["variant"]]
        rule = Rule(**{**v["rule"], "gates": tuple(map(tuple, v["rule"]["gates"]))})
        panels, cuts, rows, dates = prepare(scale, v.get("volume", False))
        p = panels[v["variant"]]
        g = real_grade(period(p, cuts[1], p.price.shape[1], rows), rule, spec, cost)
        e, upper = g["excess"], g["excess"].mean + EXAM_T * g["excess"].se
        verdict = ("Good: profitable beyond luck" if e.t > EXAM_T else
                   f"Not good: an edge of {TARGET_BPS:g} bp or more is ruled out"
                   if upper < TARGET_BPS else "Not proven: too few independent trades to tell")
        data["exam"][scale] = {"rule": v["text"], "variant": v["variant"], "dates": dates[4:],
                               "stocks": len(rows), "excess": as_json(e), "net": as_json(g["net"]),
                               "win_rate": g["win_rate"], "upper": upper, "verdict": verdict}
        print(f"{scale}, {dates[4]} to {dates[5]}, {len(rows)} stocks\n  {v['text']} "
              f"({v['variant']} prices)\n  {e.n} trades on {e.clusters} days, {g['win_rate']:.0%} "
              f"made money, {e.mean:+.1f} bp per trade beyond the market (t = {e.t:+.2f}), "
              f"{g['net'].mean:+.1f} bp as traded\n  needed for a {TARGET_BPS:g} bp edge: "
              f"{e.needed():,} trades\n  {verdict}\n")
    path.write_text(json.dumps(data, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
