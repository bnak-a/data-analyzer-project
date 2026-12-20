# Data Analyzer Project: grading trading strategies with QR regression and GBM

Pick a stock (or any price series that Geometric Brownian Motion can model), fit GBM to it,
run a trading strategy on the real history and on many simulated GBM paths, grade the
strategy with a QR-decomposition regression and its residuals, try to improve the strategy
from those residuals, and show how effective it is on that stock in a dashboard.

Everything runs on **10-minute bars** of regular trading hours (39 bars a day, 252 days a
year, so one bar is `dt = 1/9828` of a year).

```
stock prices ──► 10-min bars ──► calibrate GBM (mu, sigma, trading hours only)
                                         │
              ┌──────────────────────────┴───────────────────────────┐
              ▼                                                      ▼
   real history                                         300 GBM paths, same length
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
python -m pytest -q                                   # 125 tests, ~5 s

python dashboard_cli.py --demo                        # synthetic SIM-* series, no internet
python dashboard_cli.py --ticker AAPL NVDA SPY TSLA   # last ~60 days from Yahoo Finance
python dashboard_cli.py --csv prices.csv:XYZ          # your own file (Datetime, Close)
# then open dashboard/index.html in a browser

python backtest_cli.py                                # strategies on pure GBM + QR alpha test
python -m trading.tune_demo                           # tune on GBM paths, score on fresh ones
python cli.py data/sample_sales.csv -y revenue -x "sqrt(ad_spend)" price promo   # original toolkit
```

## Project layout

| Folder / file | What it does |
|---|---|
| `regression/` | The original QR least-squares toolkit (the math engine for everything else) |
| `simulation/` | GBM simulator and stock calibration from real 10-minute bars |
| `trading/` | Strategies, backtester, QR alpha regression, parameter tuning |
| `analysis/` | Per-stock pipeline: calibrate → simulate → tune → grade → adjust |
| `dashboard/` | `template.html` (source), `index.html` + `results.json` (generated) |
| `cli.py` | Regression CLI on any CSV |
| `backtest_cli.py` | Strategy backtest + alpha test on GBM paths |
| `dashboard_cli.py` | Builds the per-stock dashboard |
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

## Latest results (generated 2026-12-20, 2026-09-25 → 2026-12-18, 300 paths, 1 bp cost)

| Stock | Strategy | GBM sigma (trading hrs) | Test Sharpe | Buy & hold test Sharpe | Alpha t | Percentile vs GBM | Verdict |
|---|---|---|---|---|---|---|---|
| AAPL | momentum | 0.17 | 2.97 | -0.60 | 1.01 | 96 | Effective |
| AAPL | MA crossover | 0.17 | 0.93 | -0.60 | 0.46 | 79 | No edge |
| NVDA | momentum | 0.39 | 6.03 | 3.32 | 1.40 | 96 | Effective |
| NVDA | MA crossover | 0.39 | 6.38 | 3.32 | 1.48 | 96 | Effective |
| SPY | momentum | 0.13 | 8.30 | 2.13 | 2.46 | 100 | Effective |
| SPY | MA crossover | 0.13 | 8.80 | 2.13 | 2.57 | 99.7 | Effective |
| TSLA | momentum | 0.32 | 5.08 | 3.34 | 1.05 | 93 | Weak evidence |
| TSLA | MA crossover | 0.32 | 4.36 | 3.34 | 0.77 | 83 | Weak evidence |

The residual-based adjustment was not triggered for any of these (residual regressions were
not significant), so the adjusted and unadjusted results are identical.

**Read these with caution.** The test window is only ~17 trading days, and the GBM null is
probably too easy to beat (see open issues), so "Effective" here is likely optimistic.

## Open issues and guesses to revisit

- **GBM null has no volatility clustering or fat tails.** Real intraday returns do, which
  likely lets real stocks look "Effective" too often. Proposed fix: a block-bootstrap null
  (resample blocks of the stock's own returns) alongside or instead of GBM.
- **Classical t-stats over-reject slightly** because residuals are heteroskedastic.
  Robust (HC/Newey-West) standard errors are not added yet.
- **Drift is unidentifiable** from ~60 days of data; only sigma is precisely estimated.
  Longer history needs a data source beyond Yahoo's 60-day intraday limit.
- Guesses that are placeholders: 6.5-hour session (39 bars/day); long/flat positions only;
  70/30 tune/grade split; strategy grids (`analysis/pipeline.py: GRIDS`); verdict thresholds
  95/80/5; residual adjustment rule (F p < 0.05, go flat when predicted residual is
  below average); 1 bp cost in the dashboard, 5 bps in the tune demo; Sharpe as the tuning
  objective.
- `dashboard_cli.py --ticker` help text says it needs yfinance; it actually uses only the
  standard library.

## Continuing in Claude Code (VS Code)

1. `git clone https://github.com/bnak-a/data-analyzer-project.git` and open the folder in VS Code.
2. Create the venv and `pip install -r requirements.txt` (see Quick start), run the tests.
3. Open Claude Code in VS Code. It reads `CLAUDE.md`, which points it at this README for
   the full context. A good first prompt: *"Read README.md and the open issues, then let's
   add the block-bootstrap null."*
