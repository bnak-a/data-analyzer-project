# Project context for Claude Code

Read README.md first: it describes the goal, everything built so far, the latest results
and the open issues.

Goal: take a chosen stock (or any GBM-modelable series), fit GBM on 5-minute trading-hours
bars, run a strategy on the real history and on GBM paths, grade it with QR regression and
its residuals, adjust it from the residuals, and show effectiveness per stock in a dashboard
(dashboard_cli.py -> dashboard/index.html). All work should build toward this.

Conventions:
- 5-minute bars, 78 per day (10-minute, 39 per day, with --bar-minutes 10; write windows with
  bars_for(minutes) or BARS_PER_DAY, never as fixed bar counts), annualized mu/sigma; strategy windows are in bars.
- Volatility is trading-hours only (overnight gaps dropped).
- All regressions go through regression.fit_ols (reduced QR).
- Null paths and refinement paths come from simulation.HistoryModel (history-shaped GBM).
- improve_cli.py keeps the last 30% of days as an exam that can be taken once. Do not look at
  those days for any other reason, and count every version tried.
- Trading is pretend money only (paper_trade.py). Never add a broker connection or real orders.
- Mark placeholder choices with "GUESS" in comments.
- Run tests with `python -m pytest -q` (needs requirements.txt installed).
