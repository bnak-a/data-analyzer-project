# How large firms trade the Nasdaq, and what this program can test

Researched 2026-12-31. No large firm publishes its trading rules. What is public is what kind of
business each one says it is in, and academic papers on the same kinds of trading. The strategies in
`trading/nasdaq.py` come from the papers. They are not any firm's actual strategy.

## What the firms do

| Kind of trading | Firms | What is public | Can it be tested here? |
|---|---|---|---|
| Market making: quote a buying and a selling price all day and earn the gap | Citadel Securities, Virtu, Jane Street | Citadel Securities says it executes [about 35% of US retail share volume](https://www.citadelsecurities.com/news-and-insights/global-market-intelligence/1h-2026-market-structure-flows/). Virtu's [2025 annual report](https://ir.virtu.com/static-files/9eb593ae-ae7d-42bb-baa3-e0cbaa179c6b) describes very many trades, each with a small profit | **No.** It needs live order books, a place in the queue and speeds far below a second. "Liquidity provider" is a distant relative |
| Fund arbitrage: trade a fund such as QQQ against the stocks inside it | Jane Street, Virtu | Jane Street [prices over 10,000 funds](https://www.janestreet.com/client-offering/?tab=etfs). Virtu can create and redeem fund shares | **No.** The gaps close long before a 5-minute bar ends |
| Statistical arbitrage: bet that related stocks that moved apart come back together | D. E. Shaw, Morgan Stanley's PDT, Renaissance | [Positions held for seconds to days](https://en.wikipedia.org/wiki/Statistical_arbitrage) across hundreds or thousands of stocks. Renaissance's Medallion is [quoted as right 50.75% of the time](https://quartr.com/insights/edge/renaissance-technologies-and-the-medallion-fund), with heavy borrowing | **A simple version:** "Relative value" |
| Hedging before the close: option sellers and leveraged funds must trade in the direction of the day's move | Option market makers, leveraged funds | [Baltussen and others (2021)](https://academicweb.nd.edu/~zda/intramom.pdf), whose data include the Nasdaq-100 future | **Yes:** "Last half hour" |
| Intraday trend following | Small research firms and day traders | [Beat the Market (2024)](https://alexandria.unisg.ch/server/api/core/bitstreams/a99aba00-f967-49b3-aceb-f544dc386e0b/content), [Can Day Trading Really Be Profitable? (2023)](https://papers.ssrn.com/abstract=4416622) | **Yes:** "Unusual move" and "Opening range" |

Why the firms' edge does not carry over: they earn the gap between buying and selling prices, or pay
almost none of it, on very many small trades. The rules here pay it on every trade.

## Results on practice days

QQQ, or 20 large Nasdaq stocks, at a cost of 0.02% per round trip. The last 30% of days were not
looked at.

| Strategy | Prices | Practice days | Trades | Before costs | After costs | Verdict |
|---|---|---|---|---|---|---|
| Last half hour | hourly, QQQ | 511 | 501 | -0.029% | -0.049% | Doesn't work |
| Relative value | hourly, 20 stocks | 511 | 1,943 | -0.034% | -0.054% | Doesn't work |
| Liquidity provider | 5-minute, 20 stocks | 42 | 1,817 | -0.041% | -0.061% | Doesn't work |
| Unusual move | 5-minute, QQQ | 42 | 55 | +0.039% | +0.019% | Not enough trades to tell (about 301 needed) |
| Opening range | 5-minute, QQQ | 42 | 41 | +0.027% | +0.007% | Not enough trades to tell (about 275 needed) |

- Settings are the papers' where they give them; the 1% and 0.5% gaps are guesses. None was tuned.
- **Seven versions were tried, not five.** The first versions of Relative value and Liquidity provider
  also traded the first bar of the day, whose move includes the night. The paper leaves nights out,
  so these now do too. The first versions also failed: -0.017% and -0.016% after costs.
- Independent replications of the opening range found
  [nothing left after costs](https://www.mql5.com/en/blogs/post/776235) and
  [a loss on 2015 to 2019](https://www.quantconnect.com/forum/discussion/21814/opening-range-breakout-on-nasdaq-100-futures-pre-registered-replicated-with-real-orders-failed-out-of-sample/).
- The 20 stocks are among today's largest, which flatters holding them. Profits are judged beyond each
  stock's own drift, which removes most of that.

## What was simplified

- **Last half hour:** a fund instead of futures. The live trader gets out at 15:55, because it
  cannot place an order at the closing price once it knows that price.
- **Unusual move:** checked every 5 minutes, not every 30; no volume-weighted price; no borrowing.
- **Opening range:** the range uses the opening price and the 5-minute close, not the highs and lows in
  between, and there is no profit target.
- **Relative value and Liquidity provider:** a fixed gap to the Nasdaq-100 instead of ranking hundreds
  of stocks ([Khandani and Lo, 2008](https://nber.org/system/files/working_papers/w14465/w14465.pdf)).
  Beta is taken as 1 for the signal. The money shown is the stock's alone; the verdict takes out the
  Nasdaq's move, and does not charge for the hedge.
- **The live trader checks every 5 minutes.** For Relative value the table above was made with hourly
  checks, so live it will trade more often and its results are not directly comparable.
