"""Minimal CLI.

    python cli.py data.csv                          # list columns
    python cli.py data.csv -y sales -x TV radio     # fit and print the summary
    python cli.py data.csv -y sales -x TV radio --predict TV=100 radio=20
    python cli.py data.csv -y sales -x TV radio --diagnostics

    python cli.py data.csv -y revenue -x "sqrt(ad_spend)" price promo \\
        --optimize ad_spend=1 --fix price=20 promo=1   # choose ad_spend; each unit costs 1

Inputs may be expressions:  "log(TV)"  "center(TV)^2"  "TV*radio"  "sin(week, 52)"
"""

import argparse
import sys

import numpy as np

from regression import (
    breusch_pagan, condition_number, design_matrix, fit_ols, list_columns, load_csv, optimize_levers,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fit OLS to a CSV via QR.")
    ap.add_argument("csv")
    ap.add_argument("-y", help="output column")
    ap.add_argument("-x", nargs="+",
                    help='input columns or expressions, e.g. TV "log(TV)" "TV*radio"')
    ap.add_argument("--no-intercept", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--diagnostics", action="store_true",
                    help="Breusch-Pagan test and condition number")
    ap.add_argument("--predict", nargs="+", metavar="COL=VALUE",
                    help="raw column values for one new row, e.g. TV=100 radio=20")
    ap.add_argument("--optimize", nargs="+", metavar="LEVER=COST",
                    help="choose these inputs to maximize revenue - cost*lever, "
                         "e.g. ad_spend=1")
    ap.add_argument("--fix", nargs="+", metavar="COL=VALUE", default=[],
                    help="values for non-lever inputs (default: their mean)")
    ap.add_argument("--draws", type=int, default=2000, help="beta draws for uncertainty")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    def pairs(items, flag):
        out = {}
        for item in items:
            k, sep, v = item.partition("=")
            if not sep:
                ap.error(f"{flag} takes COL=VALUE pairs, got {item!r}")
            out[k.strip()] = float(v)
        return out

    if not (args.y and args.x):
        print("columns:", ", ".join(list_columns(args.csv)))
        print("choose with:  -y OUTPUT -x INPUT [INPUT ...]")
        return 0

    ds = load_csv(args.csv, y=args.y, x=args.x)
    if ds.n_dropped:
        print(f"dropped {ds.n_dropped} rows with missing values", file=sys.stderr)

    A, names = design_matrix(ds.X, ds.x_names, intercept=not args.no_intercept)
    res = fit_ols(A, ds.y, names)
    print(f"{ds.y_name} ~ {' + '.join(ds.x_names)}")
    print(res.summary(args.alpha))

    if args.diagnostics:
        print()
        if res.has_const:
            print(breusch_pagan(res))
        print(f"condition number: {condition_number(res):.4g} raw, "
              f"{condition_number(res, scale=True):.4g} scaled (>30 suggests collinearity)")

    if args.predict:
        point = {k: np.array([v]) for k, v in pairs(args.predict, "--predict").items()}
        need, got = set(ds.features.columns), set(point)
        if need != got:
            ap.error(f"--predict needs exactly: {', '.join(ds.features.columns)} "
                     f"(missing {sorted(need - got)}, extra {sorted(got - need)})")
        X_new = ds.features.transform(point)
        a, _ = design_matrix(X_new, intercept=not args.no_intercept)
        pr = res.predict(a, alpha=args.alpha)
        lvl = f"{100 * (1 - args.alpha):g}%"
        at = ", ".join(f"{c}={point[c][0]:g}" for c in ds.features.columns)
        print(f"\nprediction at {at}: {pr.mean[0]:.4f}")
        print(f"  {lvl} CI (mean):  [{pr.ci[0, 0]:.4f}, {pr.ci[0, 1]:.4f}]")
        print(f"  {lvl} PI (new y): [{pr.pi[0, 0]:.4f}, {pr.pi[0, 1]:.4f}]")

    if args.optimize:
        opt = optimize_levers(
            res, ds.features, ds.raw,
            levers=pairs(args.optimize, "--optimize"),
            fixed=pairs(args.fix, "--fix"),
            intercept=not args.no_intercept,
            n_draws=args.draws, alpha=args.alpha, seed=args.seed,
        )
        print("\n== optimize ==")
        print(opt.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
