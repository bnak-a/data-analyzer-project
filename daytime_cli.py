"""Test a dozen different once-a-day strategies on ~3 years of prices and ~420 stocks.

    python daytime_cli.py          # refine on simulated GBM markets, trade real past days
    python daytime_cli.py --exam   # then, once: the best idea on days kept untouched, if it
                                   # beat what luck alone gives the best of a dozen ideas

See analysis/daytime.py for the ideas and the method. Results go to dashboard/daytime.json.
The untouched days are the same ones improve_cli.py keeps for its hourly exam, and they can be
used once by either tool.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

import improve_cli
from analysis import daytime as dt
from analysis.improve import TARGET_BPS, grade_trades
from simulation import parse_chart

OUT = improve_cli.HERE / "dashboard" / "daytime.json"


def load_cube(exam: bool = False) -> tuple[dt.Cube, int]:
    """(prices, first exam day). Without `exam`, later days are dropped before any use."""
    tickers = (improve_cli.HERE / "data" / "universe.txt").read_text().split()
    charts = {t: c for t in tickers if (c := improve_cli.load(t, "1h", "730d"))}
    full = max(len(c["timestamp"]) for c in charts.values())
    charts = {t: c for t, c in charts.items() if len(c["timestamp"]) > 0.95 * full}
    field = lambda f: {t: parse_chart(c, "1h", field=f) for t, c in charts.items()}
    opens, closes, volumes = field("open"), field("close"), field("volume")
    # The exam starts on the date improve_cli.py wrote down, so both keep the same days.
    dates = json.loads(improve_cli.OUT.read_text())["dates"]["hourly"]
    until = dates[5] if exam else dates[3]
    cut = lambda x: {t: s[s.index.normalize() <= until] for t, s in x.items()}
    cube = dt.build_cube(cut(opens), cut(closes), cut(volumes))
    return cube, int(np.searchsorted(cube.days, dates[4]))


def exam_used() -> bool:
    for path in (improve_cli.OUT, OUT):
        d = json.loads(path.read_text()) if path.exists() else {}
        if "exam_already_used_by" in d or "hourly" in d.get("exam", {}):
            return True
    return False


def _start(model, practice):
    global _model, _practice
    _model, _practice = model, practice


def _luck(seed):
    return dt.luck(_model, _practice, seed)


def as_row(idea: str, r: dict, null: np.ndarray, best: np.ndarray, cube: dt.Cube) -> dict:
    g, fits, tr = r["grade"], r["fits"], r["trades"]
    row = {"idea": idea, "what": dt.IDEAS.get(idea, "whichever idea did best in simulation"),
           "trades": int(len(tr["net"])), "days": g.n, "net": g.mean, "gross": g.mean + dt.COST,
           "se": g.se if g.n > 1 else None, "t": g.t, "verdict": g.verdict(),
           "win_days": float(np.mean(r["daily"][np.isfinite(r["daily"])] > 0)) if g.n else None,
           "luck_t": float(np.quantile(null, 0.95)), "p": float((1 + (null >= g.t).sum()) / (1 + len(null))),
           "p_best": float((1 + (best >= g.t).sum()) / (1 + len(best))),
           "days_needed": dt.days_needed(g, TARGET_BPS) if g.sd else None}
    if fits:
        f = fits[-1]
        row |= {"plan": f.plan.text(), "pattern_p": f.edge.p_value, "shrink": f.edge.shrink,
                "sim_net": f.sim_net, "refits": [{"plan": x.plan.text(), "sim_net": x.sim_net,
                                                  "idea": x.plan.idea, "log": x.log} for x in fits]}
    if len(tr["net"]):
        every = np.nan_to_num(r["daily"])
        row["curve"] = np.cumsum(every)[dt.WARM:].round(2).tolist()
        n = np.bincount(tr["row"], minlength=len(cube.names))
        total = np.bincount(tr["row"], weights=tr["net"], minlength=len(cube.names))
        if idea != "market":
            row["by_stock"] = {t: [int(k), round(float(x / k), 1)]
                               for t, k, x in zip(cube.names, n, total) if k}
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--exam", action="store_true", help="grade the best idea on untouched days, once")
    ap.add_argument("--luck", type=int, default=200, help="no-edge markets to compare with")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    if not improve_cli.OUT.exists():
        ap.error("run improve_cli.py first: it fixes which days are kept for the exam")
    if a.exam:
        return exam(a.out, ap)

    cube, _ = load_cube()
    model = dt.fit_market(cube)
    practice = dt.Practice(model)
    res = dt.walk_forward(cube, practice)
    with ProcessPoolExecutor(a.jobs, initializer=_start, initargs=(model, practice)) as pool:
        nulls = list(pool.map(_luck, range(a.luck)))
    best = np.array([max(n.values()) for n in nulls])
    rows = [as_row(i, r, np.array([n[i] for n in nulls]), best, cube) for i, r in res.items()]
    top = max(rows, key=lambda r: r["t"])
    data = {"stocks": len(cube.names), "days": [cube.days[0], cube.days[dt.WARM], cube.days[-1]],
            "cost": dt.COST, "worlds": a.luck, "luck_best_t": float(np.quantile(best, 0.95)),
            "best": top["idea"], "earned_exam": bool(top["p_best"] < 0.05), "ideas": rows}
    old = json.loads(a.out.read_text()) if a.out.exists() else {}
    if "exam" in old or "exam_already_used_by" in old:
        data["exam_already_used_by"] = old.get("exam_already_used_by", old.get("exam"))
    a.out.write_text(json.dumps(data, indent=1))

    print(f"{len(cube.names)} stocks, traded {data['days'][1]} to {data['days'][2]}, "
          f"bp per position after {dt.COST:g} bp costs\n")
    print(f"{'idea':<23}{'positions':>10}{'days':>6}{'simulated':>11}{'real':>7}{'t':>7}{'p':>7}  latest plan")
    for r in sorted(rows, key=lambda r: -r["t"]):
        print(f"{r['idea']:<23}{r['trades']:>10,}{r['days']:>6}{r.get('sim_net', float('nan')):>+11.1f}"
              f"{r['net']:>+7.1f}{r['t']:>+7.2f}{r['p']:>7.3f}  {r.get('plan', 'never traded')}")
    print(f"\nWith no edge anywhere, the best of these reaches t = {data['luck_best_t']:.2f} in 1 run "
          f"of 20. The best here is \"{top['idea']}\" with {top['t']:+.2f} (p = {top['p_best']:.3f}), so "
          + ("it has earned the exam: run with --exam." if data["earned_exam"] else
             "none goes to the exam and those days stay unused."))
    return 0


def exam(path: Path, ap) -> int:
    data = json.loads(path.read_text()) if path.exists() else ap.error("run without --exam first")
    if exam_used():
        ap.error("the exam days were already used once; testing again on them would not be fair")
    if not data["earned_exam"]:
        ap.error("no idea did better than luck, so there is nothing to test")
    practice = dt.Practice(dt.fit_market(load_cube()[0]))
    cube, start = load_cube(exam=True)
    ideas = tuple(dt.IDEAS) if data["best"] == "switching" else (data["best"],)
    tr = dt.walk_forward(cube, practice, ideas)[data["best"]]["trades"]
    daily = dt.by_day(tr, len(cube.days))[start:]
    ok = np.isfinite(daily)
    g = grade_trades(daily[ok], np.flatnonzero(ok))
    verdict = ("Good: profitable beyond luck" if g.verdict() == "makes money" else
               "Not good: a useful edge is ruled out" if g.verdict() == "ruled out" else
               "Not proven: too few days to tell")
    data["exam"] = {"hourly": {"idea": data["best"], "from": cube.days[start], "to": cube.days[-1],
                               "positions": int((tr["group"] >= start).sum()), "days": g.n,
                               "net": g.mean, "t": g.t, "verdict": verdict}}
    path.write_text(json.dumps(data, indent=1))
    print(f"\"{data['best']}\", {cube.days[start]} to {cube.days[-1]}: {g.mean:+.1f} bp per position "
          f"after costs over {g.n} days (t = {g.t:+.2f})\n{verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
