# Data Analyzer Project: does your trading strategy work?

**Pick a stock, choose your rules, and get a verdict:** works, doesn't work, or not enough
trades to tell.

```bash
python app.py     # opens the page in your browser
```

It runs your rules on real past prices, of one stock or many at once, and on 2,000 simulated price histories (Geometric
Brownian Motion shaped by the stock) where only luck is possible, grades them with QR
regression, and uses the residuals to show where the strategy loses money. See
[Test your own strategy](#test-your-own-strategy). The rest of this file is the project log.

## Where the project stands (2026-12-23)

- **The direction changed on 2026-12-23**, from finding a winning short-term strategy to a tool
  that tests strategies people enter themselves. Reasons: beating trading costs in minutes is
  something professional firms struggle with, success would partly be luck, and an honest test
  is useful whatever the answer is. The original vision still holds: choose a stock, fit GBM,
  simulate, grade with QR and residuals, adjust, and show it in a dashboard.
- **Only a locked final test can say "works"** (added 2026-12-22). The last 30% of days are kept
  away from practice, and can be used once.
- **What the search found:** no strategy beat its costs. That covers 22 different
  short-timeframe rules on ~420 stocks and 15 once-a-day ideas on 417 stocks. The real patterns
  (5-minute moves partly reverse) are smaller than the cost of trading them. Its exam days were
  never used by the search. Running the tester on recent prices does look at them.
- **Brennan's choices:** pretend money only, never real orders; 5-minute bars by default with
  10-minute as an option; settings come from the first 70% of the history and are checked on
  the last 30%; choose rules in a form first, plain-English input later.
- **Trading the Nasdaq** (added 2026-12-31): five short-window strategies from published research, on the
  page and in the pretend-money trader. On practice days three don't work and two have too few trades
  to tell. See [Trade the Nasdaq](#trade-the-nasdaq).
- **Next:** plain-English strategies, CSV files in the page, volume conditions, and sending
  a strategy you typed in from the page to the pretend-money trader.

- **Nasdaq options, live** (added 2026-12-31): the top of the page looks for a QQQ option trade to make now and buys
  it with pretend money once you confirm. No strategy has been shown to make money with it. See
  [Trade Nasdaq options](#trade-nasdaq-options). Brennan wants real brokerage accounts later, once the program is refined.

## How it works underneath

Pick a stock (or any price series that Geometric Brownian Motion can model), fit GBM to it,
run a trading strategy on the real history and on many simulated GBM paths, grade the
strategy with a QR-decomposition regression and its residuals, try to improve the strategy
from those residuals, and show how effective it is on that stock in a dashboard.

Everything runs on **5-minute bars** of regular trading hours (78 bars a day, 252 days a
year, so one bar is `dt = 1/19656` of a year), or on 10-minute bars with `--bar-minutes 10`. Sections 2 to 6 below describe the first version,
which used 10-minute bars; section 7 covers what changed.

```
stock prices ──► 5-min bars ──► calibrate GBM (sigma by time of day, clustering, fat tails)
                                         │
              ┌──────────────────────────┴───────────────────────────┐
              ▼                                                      ▼
   real history                                         300 no-edge GBM paths, same length
   tune on first 70%  ◄──── same procedure on both ────►  tune on first 70%
   grade last 30% with QR                                grade last 30% with QR
   residual model → adjust?                              residual model → adjust?
              │                                                      │
              └──────────► percentile of real vs GBM "luck" ◄────────┘
                                         │
                                         ▼
                           dashboard/index.html (+ results.json)
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                   # 302 tests, ~3 min

python app.py                                         # test your own strategy in the browser

python dashboard_cli.py --demo                        # synthetic SIM-* series, no internet
python dashboard_cli.py --ticker AAPL NVDA SPY TSLA   # last ~60 days from Yahoo Finance
python dashboard_cli.py --csv prices.csv:XYZ          # your own file (Datetime, Close)
# then open dashboard/index.html in a browser

python dashboard_cli.py --ticker AAPL --bar-minutes 10   # 10-minute bars, any tool

python improve_cli.py                                 # refine the rules on ~400 stocks
python improve_cli.py --volume                        # the same, with trading volume
python daytime_cli.py                                 # 12 once-a-day ideas on ~3 years (about 7 min)
python paper_trade.py --ticker AAPL                   # pretend money on live prices
python paper_trade.py --nasdaq breakout               # a Nasdaq strategy, pretend money, live
python backtest_cli.py                                # strategies on pure GBM + QR alpha test
python -m trading.tune_demo                           # tune on GBM paths, score on fresh ones
python cli.py data/sample_sales.csv -y revenue -x "sqrt(ad_spend)" price promo   # original toolkit
```

## Project layout

| Folder / file | What it does |
|---|---|
| `regression/` | The original QR least-squares toolkit (the math engine for everything else) |
| `simulation/` | GBM simulator, history-shaped GBM, stock calibration from real 5-minute bars |
| `trading/` | Strategies, backtester, QR alpha regression, tuning, refinement on simulated paths |
| `analysis/` | Per-stock pipeline: calibrate → simulate → tune → grade → adjust |
| `dashboard/` | `template.html` (source), `index.html` + `results.json` (generated) |
| `app.py` | The strategy tester: a page on your own computer (`dashboard/app.html`) |
| `improve_cli.py` | Refines the short-timeframe rules in rounds on ~400 stocks |
| `docs/nasdaq_strategies.md` | How large firms trade the Nasdaq, and results of the versions testable here |
| `docs/nasdaq_options.md` | Trading options on QQQ: method, results and limits |
| `daytime_cli.py` | Tests a dozen once-a-day strategies on ~3 years of prices |
| `paper_trade.py` | Trades pretend money on live 5-minute prices |
| `cli.py` | Regression CLI on any CSV |
| `backtest_cli.py` | Strategy backtest + alpha test on GBM paths |
| `dashboard_cli.py` | Builds the per-stock dashboard |
| `bar_size.py` | The `--bar-minutes` option shared by the tools |
| `data/` | Sample advertising/sales CSVs and `make_samples.py` |
| `tests/` | pytest suite (statsmodels is used only as a reference in tests) |

## What has been built, in order

### 1. QR regression toolkit (`regression/`)

The starting point: an OLS regression library that solves least squares with a reduced QR
decomposition instead of the normal equations (more numerically stable, and `R` gives the
condition number for free).

- `ols.py` – `fit_ols(X, y)`: coefficients via `X = QR`, `R beta = Q'y`; standard errors,
  t and p values, confidence intervals, R², F-test, prediction confidence and prediction
  intervals. Checked against statsmodels in the tests.
- `features.py` – a safe expression parser for inputs: `log(TV)`, `sqrt(x)`, `center(x)^2`,
  `a*b` interactions, `sin(week, 52)` seasonality.
- `diagnostics.py` – Breusch-Pagan heteroskedasticity test, condition number from `R`.
- `optimize.py` – grid search over "levers" (e.g. ad spend) to maximize fitted profit,
  with uncertainty from drawing betas from their sampling distribution.
- `ols_seed.py` – the first standalone prototype (superseded by `ols.py`, kept for history).

### 2. GBM simulator with 10-minute bars (`simulation/gbm.py`)

`simulate_gbm(s0, mu, sigma, n_steps, n_paths, dt=DT, seed=None, antithetic=False)` returns
an `(n_paths, n_steps + 1)` array. Paths use the exact log-normal step
`log(S_{t+dt}/S_t) ~ N((mu - sigma²/2) dt, sigma² dt)`, so there is no discretization error.
`mu` and `sigma` are annualized so they read like quoted figures. `estimate_gbm` recovers
them from paths. Antithetic draws are available to cut Monte Carlo variance.

Key fact used later: finer bars make `sigma` precise, but `mu`'s standard error depends only
on the calendar time observed (`SE(mu) ≈ sigma/√T`). With ~60 days of data the drift is
essentially unidentifiable (AAPL: mu SE ≈ 0.36 per year).

### 3. Calibrating GBM to a real stock (`simulation/market_data.py`)

- `fetch_prices(ticker)` pulls ~60 days of 5-minute bars from Yahoo Finance's chart endpoint
  using only the standard library; `load_prices_csv` reads your own file.
- `to_bars(prices, 10min)` resamples to 10-minute closes.
- `calibrate(bars)` estimates annualized `mu`, `sigma` with standard errors.
- **Decision: trading-hours-only volatility.** The overnight move spans ~17.5 closed hours,
  not 10 minutes, so it is dropped by default (`drop_overnight=False` keeps it). Example,
  AAPL Dec 2026: sigma 0.17 trading-hours-only vs 0.25 with overnight gaps.

### 4. Strategies, backtest and QR alpha (`trading/`)

- `strategies.py` – `buy_and_hold`, `ma_crossover(fast, slow)`, `momentum(lookback)`.
  Positions are long/flat (0 or 1). Windows are in bars (defaults 39 / 195 / 195, i.e.
  1 day / 5 days / 5 days).
- `backtest.py` – `strategy_returns(prices, name, cost_bps, **params)`; the signal is
  lagged one bar so there is no lookahead; costs are charged per unit of turnover. Per-path
  Sharpe, max drawdown, etc.
- `alpha.py` – `alpha_regression`: for every path, `r_strat = alpha + beta·r_mkt (+ gamma·r_mkt²) + e`
  fitted with `fit_ols` (QR). The optional `r_mkt²` term is the Treynor-Mazuy timing test.
  On pure GBM there is no true alpha, so |t| > 1.96 should occur on about 5% of paths:
  this is the null check the method must pass before it is trusted.

### 5. Tuning (`trading/tune.py`, `trading/tune_demo.py`)

`tune(strategy, grid, train, test)` searches a parameter grid on train paths (all settings
on the same paths, common random numbers), picks the best mean Sharpe, then scores the
winner on independent test paths against buy-and-hold. The train-test gap measures
overfitting.

**Finding:** under pure GBM, tuned MA-crossover and momentum lose to buy-and-hold on fresh
paths. That is expected (GBM returns have no autocorrelation to exploit) and confirms the
tuner does not invent edge.

### 6. Per-stock pipeline and dashboard (`analysis/`, `dashboard_cli.py`)

`evaluate_stock(name, bars, strategy)` in `analysis/pipeline.py`:

1. Calibrate GBM `mu`, `sigma` from the stock's trading-hours 10-minute bars.
2. Simulate 300 GBM paths the same length as the history.
3. **Tune** the strategy's settings on the first **70%** of the stock's bars (best Sharpe).
4. **Grade** the tuned rule on the last **30%** (bars it never saw) with the QR regression
   (`analysis/grade.py`): annualized alpha, alpha t-stat, beta, information ratio,
   residual lag-1 autocorrelation, Sharpe, drawdown, exposure.
5. **Adjust from residuals** (`analysis/adjust.py`): regress the residuals on what was known
   at each bar (2h/2d volatility ratio, last-hour move, last-day move). Only if that
   regression is significant (F-test p < 0.05), stay flat on bars where it predicts a
   below-average residual. Fit on the first 70%, judged on the last 30%.
6. Steps 3–5 run **identically on every GBM path**. Those paths have no edge by construction,
   so they show what tuning luck and noise alone produce. The stock's **percentile of alpha t
   versus the GBM paths** is the verdict:
   - **Effective**: ≥ 95th percentile and positive alpha
   - **Weak evidence**: ≥ 80th percentile and positive alpha
   - **Harmful**: ≤ 5th percentile
   - **No edge**: otherwise

The real history is graded with overnight gaps removed, matching the calibration.
`analysis/demo_data.py` provides synthetic `SIM-GBM` (no edge), `SIM-TREND` (positive
autocorrelation, trend rules should help) and `SIM-REVERT` (mean reversion, trend rules
should hurt) series for checking the pipeline without market data. They are labeled `SIM-`
so they are never mistaken for real stocks.

### 7. Five-minute bars, history-shaped paths, short-timeframe rules (2026-12-22)

Everything moved from 10-minute to 5-minute bars (78 a day), and four things were added:

- **History-shaped GBM** (`simulation/history.py`). Same GBM step, but volatility follows the
  stock's own time-of-day pattern and clusters (GARCH(1,1)), and shocks are resampled from the
  stock's own, so tails are fat. Medians over 12 stocks:

  | | Real | Plain GBM | History-shaped GBM |
  |---|---|---|---|
  | Kurtosis (normal = 3) | 8.9 | 3.0 | 11.0 |
  | Volatility clustering (avg autocorrelation of abs. return, 5 to 60 min) | 0.19 | 0.00 | 0.18 |

  These are now the default no-edge paths for every strategy (`--null gbm` restores plain GBM).
- **Two short-timeframe rules** (`trading/strategies.py`): `reversion` buys a sharp drop and
  `breakout` buys a sharp rise over the last 15 to 60 minutes, hold 15 minutes to 2 hours, and
  are in cash from 15:55 every day. "Sharp" is measured against the last day's volatility.
- **Refinement on simulated paths** (`trading/refine.py`). A QR regression of each standardized
  return on the last 5, 30 and 60 minutes measures short-term predictability in the first 70%
  of the history, shrunk toward zero when it looks like noise. Paths carrying that pattern are
  simulated, 48 settings are compared on them after costs, and the winner is re-measured on
  fresh paths. If it does not clear its costs there, the tool says not to trade it. Every
  no-edge path goes through the same refit and refinement; about 2% are wrongly approved.
- **Pretend-money trader** (`paper_trade.py`, `analysis/paper.py`). See below.

**Why simulation alone cannot find an edge:** in any GBM without a planted pattern, returns are
independent, so every timing rule loses its costs. The refinement can only exploit what the
history contains. On the synthetic `SIM-TREND` and `SIM-REVERT` series, which do contain a
pattern, it approves the right rule and rejects the wrong one.

### 8. Choice of bar size (2026-12-23)

`dashboard_cli.py`, `paper_trade.py` and `backtest_cli.py` take `--bar-minutes 10`; 5 is the
default. The tuning windows cover the same spans of time at either size (15 minutes becomes 20,
since it is not a whole number of 10-minute bars). Ten-minute results never overwrite five-minute
ones: the dashboard goes to `dashboard/index_10min.html` (not committed) and pretend accounts to
`paper_log/10min/`. To run the tests on 10-minute bars, set `BAR_MINUTES=10`.

### 9. Refinement loop on ~400 stocks (2026-12-23)

`improve_cli.py` / `analysis/improve.py` refine the short-timeframe rules until there are enough
trades to judge them:

1. **Learn** one short-term pattern for all stocks together, by QR regression.
2. **Simulate** history-shaped GBM paths carrying it, and tune the rule on them after costs.
3. **Refine from residuals:** regress each trade's profit (QR) on the size of the move,
   volatility, time of day and trend. If they explain it, drop the poor trades, and keep the
   change only if it helps on fresh paths too. Repeat.
4. **Measure** on fresh paths until there are enough trades for an 80% chance of detecting a
   2 bp edge. A second version of each rule is refined on real prices from the learning period.
5. **Check** on later real prices. Fills use the next bar's opening price.
6. **Exam**, once, on the last 30% of days, only for a rule that made money beyond luck in the
   check period.

It uses 5-minute bars (60 days exist) and hourly bars (3 years exist, so far more trades). Many
stocks moving together on one day count as one event, so t statistics are clustered by day.

With `--volume`, relative volume (volume against the same time of day over the last 10 days)
joins in: the learned pattern can depend on it, the simulated paths carry it, rules can trade
only on heavy or only on light volume, and the residual step and the forecast can use it.

### 10. A dozen different once-a-day strategies (2026-12-23)

`daytime_cli.py` / `analysis/daytime.py` test ideas of a different kind: decide once, at a fixed
time of day, buy the stocks at one end of a ranking, sell short the other end, and close the
same day. The 5-minute and hourly closes at those times are the same price, so ~3 years of
hourly history can judge them instead of 60 days.

- **Walk-forward.** Every 60 days each idea is learned by QR regression, refined on simulated
  markets and filtered from its residuals, using only earlier days, then trades the next 60.
- **Simulated markets**, not single stocks: GBM for all stocks at once, sharing market and
  sector shocks, with each stock's own volatility pattern and no edge.
- **Luck of the best.** The best of a dozen ideas looks good by chance. All steps are repeated
  on 200 markets with no edge to see how good. Only an idea that beats that earns the exam.
- The tests plant an edge and check that it is found, and check that no score uses later prices.

## Test your own strategy

`python app.py` starts a small server that only this computer can reach and opens the page.
It needs nothing beyond `requirements.txt`. Stop it with Ctrl+C.

**Rules.** Buy or short when all your conditions hold: a price move, price against its average,
two averages, a new high or low, RSI, price swings, or time of day. Close after a set time, at a
profit or loss, when another condition holds, or before the market closes, whichever is first.
Prices can be 5-minute, 10-minute (60 days), hourly (~3 years) or daily (20 years, with
dividends). `SIM-REVERT`, `SIM-TREND` and `SIM-GBM` are practice stocks that work offline.

**How it decides** (`analysis/verdict.py`; rules in `trading/rules.py`):

1. Trades fill at the next bar's opening price, after costs. Overnight gaps are included when a
   trade is held overnight, unlike in the older tools, because a real trade would get them.
   **Practice and the final test.** The most recent 30% of days are locked. Practice runs on the
   days before them, as often as you like, and at best says "promising". The final test runs the
   same rules on the locked days only, and is the only thing that can say "works". It can be taken
   once per stock and price history (5- and 10-minute bars share one). Those days then join the
   practice days, and another final test opens after 15 new trading days. If the rules make too
   few trades there for a verdict, the test is not used up and the results stay hidden.
2. Each trade is scored on its profit beyond the stock's own average drift, so a rising stock is
   not mistaken for a good rule. The average and its error come from a QR regression clustered
   by day.
3. The same rules run on 2,000 no-edge paths with the stock's volatility pattern, tails, gaps
   and drift. Only 1,000 are simulated. The other 1,000 are their mirror images (antithetic
   paths): Brownian motion is symmetric, so flipping the sign of every shock gives an equally good
   path, and since volatility depends only on the size of shocks, it needs no new simulation. On
   4 stocks, 3 bar sizes and 3 rules, 1,000 pairs were worth about 1,930 separate paths. Real
   shocks are only roughly symmetric: mirrored paths passed the simulated ones' 5% mark 5.0% of
   the time on average, but between 2.8% and 8.5% for single cases (NVDA at 5 minutes).
4. **Works** (called "promising" in practice): at least 30 trades on 15 days, a profit after costs, and under a 5% chance of luck
   by both the t statistic and the simulations. **Doesn't work:** no lean towards working, and
   even the hopeful end of the 95% range is too small to matter. **Not enough trades to tell:**
   everything else, with an estimate of how many trades it would take.
5. **Every strategy you try on a stock makes "works" harder**, because one of many looks good by
   luck. The 5% is divided by the number tried, which is remembered in `strategy_log/`. In the final
   test only strategies that already saw some of the locked days count: those tested at another
   bar size, and those tested before the final test existed, which used every day.
6. The trades' residuals are regressed (QR) on trend, recent move, price swings and time of day,
   using the first 70% of the practice days. A filter is suggested only if it also helped in the
   last 30% of them. One button tests it.

**How to improve it** (`analysis/better.py`). Every practice test also tries variations of your own
rules: looser or tighter moves, shorter or longer times, other targets and stops, one rule removed.
Up to three changes that raise the t statistic most (or, while there are very few trades, the number
of trades) are picked on the first 70% of the practice days and checked on the last 30%. The page
says which of three things happened: the changes held up, they only give more trades, or nothing is
worth recommending. It also says how long your rules would need to make enough trades, and offers a
bar size with a longer history when the rules mean the same there. If you test the result, every
variation searched counts as a try. On 200 simulated histories with nothing to find it called its
changes better 13 times (6.5%), and none of those then passed as "promising" or "works".

**Many stocks at once.** Enter several symbols (up to 30), or use one of the two lists. This is the
best cure for "not enough trades to tell". It answers a different question: whether the rules work
in general, not on one stock.
- All trades count together. The money is split equally between the stocks.
- Stocks move together, so 20 stocks are not 20 times the evidence. Trades that are open at the
  same time share a cluster, as long as the average trade lasts. The simulated markets share a
  common part (beta from a QR regression) that turns wild for all stocks at once, as in a crash.
  On 3,000 markets made from 12 real stocks' days with random signs, 0.1% to 2.1% of no-edge
  results passed the 5% mark, depending on the rule.
- Stocks with under 70% of the longest history are left out, and the page says so.
- A final test uses up the final test of every stock in the group, and the days must be new for all
  of them. A group test counts as a try for each of its stocks.
- The list of large companies holds today's winners, which flatters holding them. Profit is measured
  beyond each stock's own drift, which removes most of that. The sector funds do not have this problem.

**Taking out the market.** Much of a trade's result is the whole market moving. With S&P 500 prices,
each trade is graded after subtracting beta (a QR regression) times what the S&P 500 did beyond its
own drift over the same bars. The S&P 500 is simulated along with the stock and taken out there too.
- On 12 real stocks' daily prices, a single stock then needed about half as many trades. False
  alarms were 0.9% to 3.8% on 1,200 histories with random signs, against a 5% goal.
- The money made is not changed, and a strategy that times the whole market earns no credit.
- It is left out when the S&P 500 explains over 95% of the stock's moves, as for SPY itself, and for
  practice stocks. That choice never looks at the strategy's results.
- What counts as a worthwhile profit is still set by the full swings, so the goal does not move.

**Largest likely edge.** When the verdict is not "works", it says how large an edge could still be
hiding (95% confidence). "Can't tell, but probably under 0.4% a trade" is an answer too.

**Corrected on 2026-12-22.** The drift taken off each trade used average log returns, while profits
are in percent. That flattered buying and punished shorting by about half the variance: +1.02% became
+0.53% per trade for one NVDA rule. The simulations had the same bias, which protected the verdicts,
but older "beyond holding" figures for wild stocks or long trades were too high.

**Against the S&P 500.** The page compares $10,000 in your strategy, in the stock and in the SPY fund
over the same days, with the worst fall of each. Daily prices include dividends, shorter bars do not.
Money waiting between trades earns nothing. The practice stocks have no such comparison.

**Is the verdict honest?** On 480 simulated histories with nothing to find (4 strategies, 120
each), it passed 2 of them, 0.4%. On series with a planted pattern it finds the right rule
and rejects its opposite (`tests/test_verdict.py`). Those figures are for one test on a whole
history. For the final test, 400 simulated 5-minute histories with nothing to find were each given
the most promising of 8 practice rules, and it never said "works". With a planted pattern it said
"works" on 46 of 60 histories; most of the others were "not enough trades to tell".

**Limits.** The locked days are 30% of what each bar size offers: about 18 days of 5-minute prices
or 6 years of daily ones. So practice with short bars does see days that are locked for longer ones;
those tries raise the bar instead of being blocked. Deleting `strategy_log/` forgets which final
tests were taken. 60 days of 5-minute prices often cannot settle a rule that trades rarely. Stops and
targets are checked at bar closes. Shorting ignores borrowing fees. Around-the-clock markets such
as BTC-USD work with daily bars only. The numbers behind each step marked GUESS in the code are
placeholders. A verdict is about past prices and is not a promise.

## Trade the Nasdaq

On the page, the buttons after "Trade the Nasdaq" fill in one of five short-window strategies on QQQ, a
fund that holds the Nasdaq-100, or on 20 large Nasdaq stocks. Each says which firms trade that way,
what was simplified and where it comes from. `docs/nasdaq_strategies.md` has the research, the
results and what large firms do that price bars cannot reproduce. The rules are in `trading/nasdaq.py`.

They needed these additions, which any strategy can use:

- **Buy, or short the opposite.** One set of rules trades both ways: it shorts when the mirror image of
  the conditions holds. The simulated paths and their mirror images then give nearly the same score, so
  2,000 paths are worth about 1,000.
- **New conditions:** the price against the market fund, today's move since the open or yesterday's
  close, the opening range, and the usual range for the time of day.
- **Getting out at the day's closing price**, as a market-on-close order does. It allows trades in the
  last half hour on hourly prices, which go back 3 years.
- **Which market to take out of trades:** the S&P 500 as before, or the Nasdaq-100. With the S&P 500, a
  rule that times the Nasdaq as a whole would lose most of its credit. With the Nasdaq-100, QQQ itself
  has nothing taken out. Testing the same rules against the other market counts as another try.

**Is the verdict still honest?** Of 4,000 no-edge QQQ histories, 0.1% to 0.8% passed the 5% mark of the t
statistic at the default cost, and 1.2% to 4.4% with no costs. For rules against the market on
simulated groups, 0 of 70 were called promising with costs and 11 of 220 (5.0%) without.

## Trade Nasdaq options

Press "Look for trades now" at the top of the page, during market hours (9:30 to 16:00 New York time).

The page answers first: **"Not a good time to trade"**, or a trade worth considering. The second needs a strategy with
enough evidence and a signal now. No strategy has that evidence yet: 47 modified versions were tried in a second round,
and none of the three best passed on prices they had not seen. The closest, selling a put spread with a capped loss, is
on trial with pretend money.

1. **Twelve strategies run at the same time** on fresh QQQ prices. The first time each day takes about 20 seconds,
   because each is tested again; after that it takes a second or two.
2. **The top 3 by evidence** are shown, with how to trade each one, its flaws, and when to look again.
3. **If a strategy has a signal now,** you get a ticket (under "Practice anyway" if its evidence is weak): call or put, strike and expiry, how many contracts, stop,
   target, when to get out, the most you can lose, and the odds if the strategy knows nothing.
4. **Nothing is bought until you confirm.** The trade is then watched every 20 seconds and sold at the stop, the target or
   the time limit. Keep the program running. Trades survive a restart (`options_log/`, not committed).

### On a brokerage sim account

The desk can trade on a sim account at Alpaca (they call it a paper account; it is free). It then uses that account's option prices,
balance and orders instead of made-up ones.

1. Sign up at https://alpaca.markets, open the Paper account and create API keys there.
2. On your own computer run `python broker_setup.py` and type the two keys. They are checked, then saved in your home folder,
   outside this project. Never put them in the project, on GitHub or in a chat.
3. Start `python app.py` again. The page now says trades go to your sim account. `python broker_setup.py --remove` undoes it.

Only the sim address is in the code, so it cannot touch real money. A trade is an order that may fill late, partly or not at all:
after a minute without a fill, a buying order is cancelled and a closing order is replaced by one at the market's price. If your
broker's records do not match the program's, the trade is marked and left alone until you have looked. For calls and puts a stop order also waits at the broker, so the stop works while the program is off. The other
exits (target, time limit, end of the day) and put spreads need the program, so **keep it running** while a trade is open. The connection was tested on a made-up broker that answers as Alpaca's
documentation describes. First run on a real sim account:
2026-12-31, four trades, every order filled and matched, closed the same day (`docs/nasdaq_options.md`).

`trading/broker.py` talks to Alpaca, `analysis/broker_desk.py` follows the orders.

`python trade_shares.py` watches "Unusual move" on QQQ shares, the best lead of the ten-year replay but not proven. With `--trade` it
places the trades on the sim account by itself (`analysis/share_desk.py`). Keep it running until the market closes.

`trading/nasdaq_options.py` has the strategies, `analysis/options.py` the option test, `analysis/options_desk.py` the
live part. `docs/nasdaq_options.md` has the method, the results and what to be careful about. Past option prices are
modelled, not real.

## Trading pretend money on live prices

```bash
python paper_trade.py --ticker AAPL NVDA        # during market hours, 9:30 to 16:00 New York
python paper_trade.py --ticker AAPL --replay 5  # practice on the last 5 days, any time
python paper_trade.py --nasdaq last-half-hour   # a Nasdaq strategy; also opening-range, breakout,
                                                # relative-value and liquidity
python paper_trade.py --report                  # results so far
```

It fits and refines the strategy at the start of each run, then decides at every completed
5-minute bar and fills at the first price it sees after that bar. Accounts carry over between
runs in `paper_log/` (not committed). There is no broker connection and it cannot place a real
order. It trades even when the simulations advise against it, because the point is to test the
strategy's accuracy on prices nobody has seen yet.

The `--nasdaq` strategies are traded as written, with nothing fitted, can also short, and keep separate
accounts. Their `--replay` stops before the days the page locks for its final test. Shorting ignores
borrowing fees.

## Refinement results (2026-12-23, ~420 stocks)

Profit per trade after costs (2 bp per round trip, 4 bp for a stock against the market) and
beyond the market's move, on real check-period prices: 12 days of 5-minute bars, 133 days of
hourly bars.

| Bars | Versions | Trades per version | Profit per trade | Result |
|---|---|---|---|---|
| 5-minute | 8 | 968 to 3,415 | -7.3 to +4.1 bp | 1 ruled out, 7 too few independent trades to tell |
| Hourly | 8 | 12,420 to 21,762 | -4.1 to -2.2 bp | all 8 ruled out: no 2 bp edge |

**With trading volume** (`--volume`, same check period), the 16 runs gave 7 rules not already in
the table, 5 of which use volume:

| Bars | New rules | Trades per version | Profit per trade | Result |
|---|---|---|---|---|
| 5-minute | 5 | 812 to 2,593 | -4.2 to +1.2 bp | too few independent trades to tell |
| Hourly | 2 | 13,030 and 13,894 | -2.8 and -1.0 bp | both ruled out |

Volume does carry information: 5-minute moves on light volume reverse more than those on heavy
volume (t = 4.7 for a stock against the market). But it is again far below costs. The best
volume forecast gained 0.42 bp before a 4 bp cost.

- **No version made money beyond luck**, so none went to the exam. Those days are still unused
  and can give a fair test to a better idea.
- On simulated paths (6,416 to 58,757 trades per version) no version beat its costs either.
- **There is a real pattern, but it is smaller than the cost of trading it.** Over 5 minutes,
  stocks tend to reverse part of their last move (t = -6.6). Trading it earned about 2.4 bp
  before costs on simulated paths, against a 2 bp cost, and lost 2.6 bp after costs on real ones.
- The residual step never found a filter that held up on fresh data. It suggested one, once (the
  day's trend), and that failed its confirmation.
- A stronger version forecasts each move by QR from up to 14 inputs and trades only when the
  forecast exceeds the cost. For 5 minutes ahead it is right more often than chance (t = 3.4)
  but by only 0.26 bp. At the hourly scale it has no skill over about 175,000 or more cases.
- Costs assume very liquid stocks. Smaller names in the list cost more, so real results would
  be worse. The list holds today's large companies, which flatters buying; measuring against
  the average stock removes most of that.

## Once-a-day results (2026-12-23, 417 stocks)

Real days from 2024-07-22 to 2025-12-05 that each plan had not seen, 2 bp cost per position.

| Idea | Positions | Days | Profit per position | t |
|---|---|---|---|---|
| Bet against yesterday's move | 14,406 | 343 | +1.9 bp | +1.38 |
| Bet against the last five days | 14,406 | 343 | +0.8 bp | +0.55 |
| The other nine stock rankings and combinations | 14,274 to 14,406 | 343 | -2.0 to -0.5 bp | -1.54 to -0.43 |
| Market direction | 50 | 50 | -13.6 bp | -1.93 |
| Switching to whichever did best in simulation | 14,406 | 343 | -0.6 bp | -0.38 |

- **None beat luck, so the exam days are still unused.** With no edge anywhere, the best result
  reaches t = 1.43 in 1 run of 20. The best here had 1.38 (p = 0.06).
- **Betting against yesterday's move came closest.** It would need about 1,040 trading days,
  four years, to confirm or reject a 2 bp profit. Free hourly data covers about three.
- **Improving it from its residuals did not help.** Three versions that trade only the part of
  the move the market and similar stocks do not explain made +0.2, +0.1 and -1.4 bp. They were
  tried once and are not in the code, but they count as tries: 15 ideas and one switching rule.
- The search for a winning strategy stops here. Next is a tool that tests strategies people
  enter themselves.

## Latest results (generated 2026-12-22, 2026-09-29 to 2026-12-22, 200 paths, 1 bp cost)

Unseen bars (last 30%, 19 trading days), 12 stocks together: AAPL, NVDA, SPY, TSLA, QQQ, MSFT,
AMZN, META, GOOGL, AMD, JPM, IWM.

| Strategy | Trades | Made money | Average per trade after costs | t of daily average | Verdicts |
|---|---|---|---|---|---|
| reversion | 176 | 51% | -10.9 bp | -0.73 | 11 No edge, 1 Harmful |
| breakout | 119 | 45% | -10.8 bp | -0.66 | 10 No edge, 2 Weak evidence |
| momentum | 417 | 31% | +3.0 bp | +0.32 | 7 No edge, 3 Weak evidence, 2 Effective |
| MA crossover | 158 | 36% | +6.9 bp | +0.25 | 5 No edge, 5 Weak evidence, 2 Effective |

**No strategy shows an edge.** The simulations approved neither short-timeframe rule on any of
the 12 stocks, and the unseen bars agree: they lost money on average, though by less than noise
could explain. The few "Effective" labels are among 48 tests, where 2 or 3 are expected by
chance. NVDA, rated "Effective" on 10-minute bars against plain GBM on 2026-12-20, is now "No
edge" (the bars, dates and no-edge paths all changed).

The same stocks on **10-minute bars** (generated 2026-12-23):

| Strategy | Trades | Made money | Average per trade after costs | t of daily average |
|---|---|---|---|---|
| reversion | 87 | 57% | +26.5 bp | +1.56 |
| breakout | 131 | 50% | +3.7 bp | +0.24 |
| momentum | 304 | 32% | +6.8 bp | +0.54 |
| MA crossover | 121 | 41% | +31.6 bp | +1.08 |

These look better but none is distinguishable from luck (t would need to be about 2), and the
simulations approved neither short-timeframe rule on any stock here either. Reversion going from
-10.9 to +26.5 bp on the same days just by changing the bar size shows how noisy 19 days are.

19 days is short. These results rule out a large edge, not a small one.

## Open issues and guesses to revisit

- **A winning strategy would need new information.** Past prices alone do not cover costs here,
  in short-timeframe rules or once-a-day ones. Volume did not either. Untested: news or earnings times, holding for days instead of minutes (costs
  matter less, and decades of daily prices are free), and lower-cost order types.
- **Little unseen data.** 19 trading days per stock. Yahoo keeps only ~60 days of 5-minute bars;
  paper trading adds genuinely new days, and a longer 5-minute history needs a paid source.
- **Backtest fills are slightly generous.** It trades at the same closing price that triggered
  the signal. The paper trader fills afterwards.
- **Classical t-stats over-reject slightly** because residuals are heteroskedastic.
  Robust (HC/Newey-West) standard errors are not added yet.
- **Drift is unidentifiable** from ~60 days of data; only sigma is precisely estimated.
  Longer history needs a data source beyond Yahoo's 60-day intraday limit.
- Guesses that are placeholders: 6.5-hour session (78 bars/day); long/flat positions only;
  70/30 tune/grade split; strategy grids (`analysis/pipeline.py: GRIDS`); verdict thresholds
  95/80/5; residual adjustment rule (F p < 0.05, go flat when predicted residual is
  below average); 1 bp cost in the dashboard and paper trader, 5 bps in the tune demo; the refinement grid, signal windows and approval rule
  (`trading/refine.py`, `simulation/history.py`); Sharpe as the tuning
  objective.

## Continuing in Claude Code (VS Code)

1. `git clone https://github.com/bnak-a/data-analyzer-project.git` and open the folder in VS Code.
2. Create the venv and `pip install -r requirements.txt` (see Quick start), run the tests.
3. Open Claude Code in VS Code. It reads `CLAUDE.md`, which points it at this README for
   the full context. A good first prompt: *"Read README.md and the open issues, then let's
   add robust standard errors."*
