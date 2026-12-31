# The replay of 2017 to 2026

Research scripts, not part of the program. Results: `docs/nasdaq_options.md`, "Replay of past days as if live".
Run from this folder, with sim account keys saved by `broker_setup.py`. Downloaded prices (`*.pkl`) are not committed.

1. `python data.py 2016 ... 2025`: QQQ every 5 minutes. `vxn.pkl` is the daily close of ^VXN from Yahoo.
2. `python tape.py 2024-02-01 2024-06-30` and so on: real option prices.
3. `python ivfit.py`: how real option volatility followed VXN and the day's move.
4. `python main.py`: the replay on options. `python shares.py`: on QQQ shares. `python luck_sh.py 20`: against simulated markets.
5. `exam.py` was run once on 2026, after `PLAN.txt` was written. 2026 is now used up. `breakout.py`: one strategy at several costs.
