# Options on the Nasdaq-100: method and results

Made 2026-12-31. The options desk at the top of the page (`python app.py`) runs 12 strategies on fresh prices of QQQ,
the fund that holds the Nasdaq-100. If one has a signal, it proposes a call or a put with a stop, a target and a size,
and buys it with **pretend money** only after you confirm. **None of the strategies has been shown to make money.**

## Results on practice days

Average profit per trade, as a share of the premium paid, after costs. The last 30% of days were not looked at.

| Rank | Strategy | Trades | Days | Average (95% range) | Could be luck | Stop / target | Worst trade | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | Fade a big opening move | 106 | 2024-02 to 2026-02 | +3.3% ± 8.8% | 23% | 25% / none | -81% | Too few trades to tell |
| 2 | Opening range | 40 | 2026-10 to 2026-12 | +3.1% ± 14.2% | 34% | 25% / none | -31% | Too few trades to tell |
| 3 | Seven-day low | 126 | 2007-01 to 2020-12 | +2.6% ± 8.0% | 47% | 50% / 100% | -90% | Too few trades to tell |
| 4 | Unusual move | 55 | 2026-10 to 2026-12 | +0.2% ± 7.6% | 48% | 75% / none | -27% | Too few trades to tell |
| 5 | Panic rebound | 42 | 2007-01 to 2020-12 | -0.2% ± 16.5% | 64% | 75% / 50% | -82% | Too few trades to tell |
| 6 | 50-day high | 142 | 2007-01 to 2020-12 | +3.6% ± 9.4% | 89% | 75% / none | -83% | Too few trades to tell |
| 7 | First-hour trend | 482 | 2024-02 to 2026-02 | +1.2% ± 2.9% | 21% | 35% / none | -59% | Fails |
| 8 | Overnight after a weak day | 118 | 2024-02 to 2026-02 | -0.9% ± 6.8% | 61% | 75% / 50% | -98% | Fails |
| 9 | Dip in an uptrend | 57 | 2007-01 to 2020-12 | -2.5% ± 8.0% | 82% | 25% / 100% | -55% | Fails |
| 10 | Bet against yesterday | 1756 | 2007-01 to 2020-12 | -3.0% ± 1.1% | 100% | 75% / 50% | -88% | Fails |
| 11 | Last half hour | 474 | 2024-02 to 2026-02 | -3.1% ± 1.0% | 100% | 75% / 50% | -58% | Fails |

- To count as promising, "could be luck" must be under 0.03%: 5% shared between the 162 versions tried so far (the table was made when it was 74).
- The rules are in `trading/nasdaq_options.py`, each with its source, its track record and its flaws.

The 12th strategy, the uptrend put spread, is on trial and is described below.

## Second round: modified until they make money?

Five research agents changed the rules and the options themselves: strikes in the money, longer expiries, spreads, trend and
volatility filters. They used prices from 2007 to 2020 (hourly: February 2024 to July 2025), and 47 versions. Two agents
found nothing worth a final check. The best version of each of the other three got **one** test on 2001 to 2006, prices no
test here had used. To pass, it had to make money on QQQ with under a 1.7% chance of luck (5% shared between three).

| Version | 2007 to 2020 | 2001 to 2006 (unseen) | Could be luck | SPY, 2001 to 2006 | Result |
|---|---|---|---|---|---|
| Seven-day low, call in the money, 50-day average above the 200-day | +4.8% (136 trades) | +0.4% ± 8.5% (41) | 46% | +2.1% | Fails |
| Calm uptrend, call spread 90 days out | +7.3% (111) | -1.6% ± 8.9% (41) | 64% | +1.2% | Fails |
| Uptrend, **sell** a put spread 30 days out | +6.5% (194) | +4.7% ± 5.6% (58) | 4.9% | +7.2% | Close, but does not pass |

- Averages are per trade, as a share of the money at risk, after costs. In 2007 to 2020 they are the best of many versions.
- The first two show what tuning does: good on the prices they were tuned on, nothing on the ones they were not.
- The put spread made money in both periods, mostly because the market rose: the same trades on random dates earned +5.7%
  and +2.7%. It also depends on the modelled prices: with option volatility 15% lower, almost nothing is left beyond what
  holding QQQ earns. It sells options, with a capped loss. About 7 to 8 of 10 trades won,
  and the worst lost 88% of the money at risk.
- The seven-day low is a published rule from a book that used prices from these years, so 2001 to 2006 was new to us, not to it.
- 2001 to 2006 has now been used, and cannot serve as unseen prices again. The most recent 30% of days are still untouched.

So the program says **"Not a good time to trade"** until a strategy earns enough evidence and has a signal.

### On trial: the uptrend put spread

Brennan chose on 2026-12-31 to try it with pretend money. While QQQ is above its 200-day average, the program sells a
30-day put half an expected move below the price, buys one a further expected move down, and closes both after 15
trading days.

- In the program's own test it made +5.5% ± 3.2% of the money at risk per trade (183 trades, 2007 to 2020), 79% of them
  winners, and the worst lost all of it. **Simulated histories with nothing to find made the same, +5.5%.** So the past
  profit comes from the rising market and from modelled prices that favour sellers, not from knowing when to trade.
- It is always labelled "On trial, not proven", and never makes the page say it is a good time to trade.
- There is no stop. The second put caps the loss, and the size is set so that the whole of it is at most 2% of the account.
  One contract risks about $3,500 at QQQ $670, so the pretend account now starts at $200,000.
- A spread counts as something bought for the money at risk. Its value is the distance between the strikes less what it
  costs to close, so profits and the account add up as with a broker who holds that sum as collateral.
- The buyer of a put can exercise it early. The pretend account does not show that.

## How a trade is decided

1. **Direction** comes from the strategy's rules on QQQ: a call if it should rise, a put if it should fall.
2. **Contract:** at the money, expiring in about 7 days for trades of a day or less and 30 days for longer ones.
   Options are bought, so the premium is the most that can be lost. The put spread on trial is the one exception.
3. **Stop and target:** 12 pairs are compared on the first 70% of the practice days. The pair that would have grown an
   account fastest wins, with every trade sized to lose the same amount at its stop.
4. **Size:** at most 2% of the account lost at the stop, and at most 5% paid for one trade, because a jump through the
   stop can lose all of it.
5. **Odds:** simulated GBM paths from the current price show how the same trade ends if the strategy knows nothing.

## How the evidence is made

- **Past option prices are modelled.** Real ones are not free. Each option is priced with Black-Scholes at the level of
  the Nasdaq-100 volatility index (VXN) at that moment. VXN is about 30 days, and is used for 7-day options too.
  Differences between strikes and expiries are left out.
- **Costs are a guess:** 1% of the premium for each buy and each sale, plus about a cent a share.
- **Luck** is measured on 2,000 simulated no-edge paths, which go through every step, choosing the exits included.
  There the volatility index is replaced by a QR regression of VXN on QQQ's recent swings (R² 0.53 to 0.76).
- **Is it honest?** Of 192 simulated histories with nothing to find, 5 (2.6%) passed a 5% test.

## What to know before trusting it

- **A stop does not cap the loss.** Prices jump overnight. The worst trades lost far more than their stop.
- **Live stops differ from tested ones.** The desk checks every 20 seconds while the program runs. The tests only see bar
  closes, once a day for daily strategies. Live, more trades hit the stop and they lose less beyond it.
- **The program must be running.** If it is closed, nothing sells at the target, the time limit or the end of the day. On a
  brokerage sim account the stop of a call or put also waits at the broker as an order until cancelled. Alpaca added such
  stops for options in August 2026 and does not say what sets them off, so the program keeps checking the stop too. This part
  has only been tested on the made-up broker so far. On the pretend account nothing sells at the stop either.
- **On a brokerage sim account:** prices, balance and fills come from the broker (see README). Signals still come from Yahoo's
  bars, because the tests used them. A stop must be crossed at two looks in a row (20 seconds apart), so one odd quote does not
  sell. Trades are closed on the morning of the expiry day at the latest, so they never turn into shares there. An early
  assignment of the put that was sold is possible; the trade is then marked for you to check. Sim fills are kinder than real ones.
- **How good are the modelled prices?** For every sim trade the desk keeps the broker's price next to the one the past tests
  assume, and the page shows the average gap. A large gap means the past results are off by about as much.
- **First sim session, 2026-12-31** (Alpaca paper, $100,000): four trades, all puts, on a day QQQ fell about 1%. Three gained and
  one lost, +$1,365 after fees. Four trades in one direction on one day say nothing about skill. Orders, part of the exits by
  market order, restarts and the end-of-day exit worked. No stop was reached, so stops are untested there. The program was
  down from about 15:01 to 15:35, so "Unusual move" may have been closed late.
- **Modelled prices looked too high that day:** the broker's 7-day options cost 13% to 21% less (17% on average) than the past
  tests assume. VXN looks 30 days ahead, and a holiday and a weekend were in those 7 days, so one day cannot tell how large the
  gap usually is. The broker's quotes were the free "indicative" ones.
- **Quotes:** Cboe's free option quotes are about 15 minutes old. The desk takes the volatility and the gap between buyers
  and sellers from them, and applies both to QQQ's latest price. If they cannot be reached, it estimates the price
  from VXN and says so. Cboe refused the download from the cloud computer this was built on, so this part has only been
  tested on made-up data in the layout its quotes are expected to have. Each ticket says which kind of price it uses.
- The practice days move forward over time, so the tests are repeated on slightly newer days. A strategy that turns
  "promising" one day may be luck. The pretend trades are the real test: judge none before about 30 of them.

## Replay of past days as if live, 2017 to 2026

Brennan asked to run the program on past days as if they were live and to let it adjust itself. Every Monday it looked at how
94 versions of the 12 strategies (the originals and 82 changes from `analysis/better.py`), each with 12 stops and targets, would have
done until then, and picked what to trade that week. It never saw later prices. QQQ every 5 minutes since 2016 and
real option prices since February 2024 come from Alpaca. Earlier option prices are modelled. `research/replay` has the scripts.

**Options, at real option prices, February 2024 to December 2026** (1% cost per buy or sell):

| How it trades | Trades | Average per trade | $100,000 became |
|---|---|---|---|
| Rules as they are | 4,006 | -0.29% ± 0.92% | $69,900 |
| Adjusts to the best version so far | 3,325 | -0.38% ± 1.41% | $39,300 |
| Adjusts, and trades only on a clearly good record | 69 | -6.39% ± 8.67% | $82,700 |
| Adjusts, and a QR forecast must expect a gain | 754 | -1.07% ± 3.16% | $70,300 |

- **Adjusting did not help.** None of the four is clearly better or worse than zero per trade, and all four lost money.
- **A mistake that looked like a fortune.** With the first price model the QR version turned $100,000 into about $3 million by 2025.
  It had learned a flaw of the model: real options get dearer when QQQ falls, and the model ignored that. At real prices it lost. The
  model was then fitted to real 2024-25 prices, and the profit was gone.
- **Costs are the reason.** Without buying and selling costs the unchanged rules make +0.9% per option trade (modelled, 2017-25). One
  round trip costs about 2%.

**The same signals on QQQ shares, 2017 to 2025**, before costs. "Luck" is the share of 120 simulated no-edge markets that did as well:

| Strategy | Trades | Average | t | Luck |
|---|---|---|---|---|
| Unusual move | 3,796 | +0.024% | 3.2 | 0 of 120 |
| First-hour trend | 2,257 | +0.037% | 1.8 | 1 of 120 |
| Opening range | 2,250 | +0.021% | 1.5 | 13 of 120 |
| Last half hour | 2,252 | +0.011% | 1.4 | 9 of 120 |

"Unusual move" is the best lead so far, **not proven**. It was fixed as the only candidate before 2026 was opened. There it made
+0.020% per trade after 0.005% costs (388 trades, t 0.9). That is a gain, but short of the bar set beforehand (t 1.65), which one year
could hardly have reached. All ten years, depending on the cost of a round trip:

| Cost | A year | Worst fall | t |
|---|---|---|---|
| 0.005% | +7.8% | -10% | 2.7 |
| 0.01% | +5.6% | -14% | 2.0 |
| 0.02% | +1.2% | -22% | 0.6 |
| 0.03% | -2.9% | -32% | -0.9 |

Holding QQQ made +18.8% a year, with a worst fall of 36%. The idea was published in 2024, so its authors had seen most of these years.

2026 and the locked days of QQQ's hourly and 5-minute prices are now used up, as are its daily ones since 2017. Only new days can prove anything about QQQ.

### Trading it on the sim account

`python trade_shares.py --trade` trades "Unusual move" on QQQ shares in the Alpaca sim account, without a question per trade. Each trade
uses the whole account and borrows nothing. It buys or shorts, as in the replay. On five real December days fed to it bar by bar, all
12 trades opened and closed at the same times as the replay's, except that it leaves 3 minutes before the close instead of at it.

- A stop order 2% away waits at Alpaca in case the program fails. The replay had none; it would have touched 2 of 4,160 trades.
- Live signals use Yahoo's prices. They differ from Alpaca's by about 0.001% on average, but a signal near its line can still come a bar
  earlier or later, or not at all: since mid-November 38 of 53 trades opened and closed at the same time with both.
- One session proves nothing. At the size of edge seen so far, it takes years of trades to tell it from luck.
- The replay counted 16:00 as the close on the 19 half days since 2016. Corrected, the results above do not change (t 3.2 and 0.9).

## Every strategy the research round tried, on shares

Five research agents each took one family and fixed the settings before testing. Profit per trade after 0.02% costs, and
beyond the average drift. For stocks, beyond the Nasdaq-100's move as well. The 14 or 20 stocks are among today's largest,
which flatters buying them.

| Strategy | Prices | Traded | Trades | After costs | Beyond drift | Could be luck |
|---|---|---|---|---|---|---|
| 200-day average | daily | QQQ | 50 | +3.23% | -1.05% | 0.89 |
| 12-month momentum | daily | QQQ | 135 | +1.54% | +0.08% | 0.42 |
| Fast and slow momentum agree | daily | QQQ | 116 | +1.32% | -0.14% | 0.64 |
| RSI2 pullback in uptrend | daily | QQQ | 57 | +0.50% | +0.24% | 0.19 |
| 50-day high breakout | daily | QQQ | 142 | +0.65% | -0.04% | 0.57 |
| Double 7s | daily | QQQ | 126 | +0.48% | -0.12% | 0.62 |
| Overnight after weak day | hourly | QQQ | 125 | +0.12% | +0.03% | 0.38 |
| Uptrend while calm | daily | QQQ | 59 | +2.15% | -0.18% | 0.61 |
| Daily index reversal | daily | QQQ | 1,756 | -0.03% | -0.03% | 0.78 |
| Panic rebound | daily | QQQ | 42 | +0.47% | +0.12% | 0.44 |
| Hold only calm markets | daily | QQQ | 67 | +2.36% | +0.13% | 0.42 |
| First-hour trend | hourly | QQQ | 509 | +0.04% | +0.04% | 0.18 |
| Fade big opening move | hourly | QQQ | 112 | -0.00% | -0.00% | 0.51 |
| Weekly loser rebound | daily | 14 large | 1,171 | +0.84% | +0.36% | 0.04 |
| Weekly laggard reversal | daily | 14 large | 2,332 | +0.24% | +0.29% | 0.02 |
| End-of-day loser rebound | hourly | 20 large | 1,054 | -0.00% | -0.00% | 0.53 |
| One-day crash rebound | daily | 14 large | 70 | -1.67% | -1.67% | 0.99 |
| Monthly laggard reversal | daily | 14 large | 827 | -1.22% | -0.86% | 0.99 |
| Six-month leaders | daily | 14 large | 518 | +3.21% | +0.35% | 0.24 |
| 52-week high | daily | 14 large | 201 | +13.48% | -0.20% | 0.55 |

The two weekly reversal rules look best, but not after allowing for 27 tries, and they trade single stocks, not the
Nasdaq. Trend rules held for months are left out of the desk because an option loses value every day it is held.
