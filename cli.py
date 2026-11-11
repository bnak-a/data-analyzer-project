"""Minimal CLI.

    python cli.py data.csv                          # list columns
    python cli.py data.csv -y sales -x TV radio     # fit and print the summary
    python cli.py data.csv -y sales -x TV radio --predict 100 20
    python cli.py data.csv -y sales -x TV radio --diagnostics
"""

import argparse
import sys

import numpy as np

from regression import breusch_pagan, condition_number, design_matrix, fit_ols, list_columns, load_csv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fit OLS to a CSV via QR.")
    ap.add_argument("csv")
    ap.add_argument("-y", help="output column")
    ap.add_argument("-x", nargs="+", help="input columns")
    ap.add_argument("--no-intercept", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--diagnostics", action="store_true",
                    help="Breusch-Pagan test and condition number")
    ap.add_argument("--predict", nargs="+", type=float, metavar="X",
                    help="one value per input column")
    args = ap.parse_args(argv)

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
        if len(args.predict) != len(ds.x_names):
            ap.error(f"--predict needs {len(ds.x_names)} values ({', '.join(ds.x_names)})")
        a, _ = design_matrix(np.array([args.predict]), intercept=not args.no_intercept)
        pr = res.predict(a, alpha=args.alpha)
        lvl = f"{100 * (1 - args.alpha):g}%"
        print(f"\nprediction at {dict(zip(ds.x_names, args.predict))}: {pr.mean[0]:.4f}")
        print(f"  {lvl} CI (mean):  [{pr.ci[0, 0]:.4f}, {pr.ci[0, 1]:.4f}]")
        print(f"  {lvl} PI (new y): [{pr.pi[0, 0]:.4f}, {pr.pi[0, 1]:.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
