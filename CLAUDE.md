# Project context for Claude Code

Read README.md first: it describes the goal, everything built so far, the latest results
and the open issues.

The main product is app.py: a person picks a stock, enters their own rules, and gets a verdict
(works, doesn't work, not enough trades to tell). The search for a winning strategy ended on
2026-12-23 with no strategy beating its costs; do not restart it unless asked. README.md, "Where
the project stands", has the reasons, the choices made and what is next.

Goal: take a chosen stock (or any GBM-modelable series), fit GBM on 5-minute trading-hours
bars, run a strategy on the real history and on GBM paths, grade it with QR regression and
its residuals, adjust it from the residuals, and show effectiveness per stock in a dashboard
(dashboard_cli.py -> dashboard/index.html). All work should build toward this.

Conventions:
- 5-minute bars, 78 per day (10-minute, 39 per day, with --bar-minutes 10; write windows with
  bars_for(minutes) or BARS_PER_DAY, never as fixed bar counts), annualized mu/sigma; strategy windows are in bars.
- Volatility is trading-hours only (overnight gaps dropped).
  Exception: app.py (analysis/verdict.py, trading/rules.py) has its own bar sizes per test
  (TIMEFRAMES) and includes overnight gaps, because a trade held overnight really gets them.
- A verdict must stay hard to fool: any change to analysis/verdict.py has to keep false "works"
  on no-edge paths under 5% (test_luck_rarely_passes), and count every strategy tried.
- analysis/better.py searches variations on practice days only. Report how many it tried, and keep
  counting all of them as tries when its result is tested (Attempts._count).
- Group tests (verdict.Group) must allow for stocks moving together: cluster with
  verdict.periods, and simulate with verdict.common_part. A final test uses up every stock in it.
- Trades are graded with the S&P 500's moves taken out (verdict.Hedge). Whether to do so must never
  depend on the strategy's results, and simulated trades must get exactly the same treatment.
- trading/nasdaq.py holds strategies from published papers. Do not tune them on real prices; say what was
  simplified, and never present one as a firm's real strategy. Grade them against QQQ (market "nasdaq").
- Options (analysis/options.py, options_desk.py, trading/nasdaq_options.py): bought calls and puts on QQQ, never sold
  alone. One exception, chosen by Brennan as a pretend-money trial: a put spread, whose loss is capped. Past option prices are modelled; always say so. Raise TRIED for every new strategy tested on Nasdaq prices,
  kept or not. Nothing is bought without the user confirming that ticket. Simulated and real histories must be priced
  the same way when compared with luck.
- Conditions that have a direction need a mirror image (rules.mirror), for strategies that go both ways.
- luck_paths returns 2 * n_paths paths: the second half mirrors the first (no-signal paths only).
- app.py locks the last 30% of days (verdict.lock_bar). Practice must never receive those prices,
  only the final test may say "works", and it is taken once per stock and price history. Do not run
  a final test on a real stock for the user, or look at its locked days, unless asked.
- The page is one plain HTML file (dashboard/app.html) and app.py uses only the standard library
  for the server. It listens on this computer only. Keep it that way.
- All regressions go through regression.fit_ols (reduced QR).
- Null paths and refinement paths come from simulation.HistoryModel (history-shaped GBM).
- improve_cli.py keeps the last 30% of days as an exam that can be taken once. Do not look at
  those days for any other reason, and count every version tried.
- Trading is pretend money only. Brennan asked on 2026-12-31 for a brokerage SIM account (trading/broker.py, Alpaca paper;
  analysis/broker_desk.py). Only the sim address may be in the code. Real orders wait until Brennan asks for them.
- Broker keys live in the user's home folder (broker.KEYS). Never read, print, log, commit or ask for them.
- Every order's name is saved before it is sent, and a lost answer is looked up by that name, never sent again.
- trade_shares.py --trade places sim trades without asking. Run it for Brennan only for a session Brennan approved.
- A stop waits at the broker for calls and puts (BrokerDesk._protect). Cancel it, and see that it is gone, before any other exit.
- Mark placeholder choices with "GUESS" in comments.
- Run tests with `python -m pytest -q` (needs requirements.txt installed).
