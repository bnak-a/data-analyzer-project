"""Test a strategy on QQQ options: buy a call when it says up and a put when it says down.

Past option prices are not free, so they are MODELLED: Black-Scholes, at the volatility that the
Nasdaq-100 volatility index (VXN) showed at that moment. That covers time value, changing volatility
and costs. It leaves out that options of different strikes and expiries have different volatilities.

  1. signals  the strategy's own trades on QQQ                                  (trading.rules)
  2. value    the option's price at every bar of each trade, after buying and selling costs
  3. exits    12 pairs of stop loss and profit target. The pair that grew an account fastest is
              chosen on the first 70% of the days, with every trade sized to lose the same at its stop.
              So a wide stop means a smaller position, not a bigger bet.
  4. grade    the average profit as a share of the premium, by QR regression clustered by day
  5. luck     the same steps, choosing the exits included, on simulated no-edge GBM paths. There VXN
              does not exist, so volatility comes from a QR regression of VXN on the price's own recent
              swings. The real history is priced that way too for this comparison.
  6. verdict  the same bar as everywhere (verdict.verdict), shared between all strategies tried

Options are bought, so the most a trade can lose is what was paid for it. One strategy on trial sells a put
spread instead: it sells a put and buys a cheaper one further down. The most that can lose is the distance
between the two less the money received. That sum is the "money at risk", and a spread is treated as something
bought for it, worth the distance less what it costs to close. So everything else works the same for both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import ndtr

from regression import fit_ols
from trading.nasdaq_options import MOST_DAYS, TESTERS, TRIED, expiry_days, most_days
from trading.rules import Market, Timeframe, clean_strategy, run

from .verdict import TRAIN_FRAC, Stock, luck_paths, path_scores, score, verdict

RATE = 0.04          # GUESS: interest rate. It barely matters for options this short
COST_SHARE = 0.01    # GUESS: cost of each buy or sell, as a share of the option's price...
COST_FLOOR = 2e-5    # GUESS: ...plus this share of QQQ's price, about a cent, and the commission
RISK = 2.0           # GUESS: % of the account a trade may lose at its stop
MOST_PAID = 5.0      # GUESS: % of the account one trade may cost. A gap through the stop can lose all of it
STOPS = (25.0, 35.0, 50.0, 75.0)      # GUESS: % of the premium. There is always a stop
TARGETS = (50.0, 100.0, None)         # % gain. None means no target
EXITS = [(s, t) for s in STOPS for t in TARGETS]
NO_STOP = [(100.0, None)]             # a spread is held to its time limit: its loss is capped already
SKEW = 0.10          # GUESS: volatility is this much higher (relative) for a put one expected move down
YEAR = 365 * 24 * 60.0                # minutes


def bs_price(spot, strike, years, vol, call) -> np.ndarray:
    """Black-Scholes price. `call` is True for a call, False for a put."""
    years, vol = np.maximum(years, 1e-9), np.maximum(vol, 1e-4)
    sd = vol * np.sqrt(years)
    d1 = (np.log(spot / strike) + RATE * years) / sd + sd / 2
    sign = np.where(call, 1.0, -1.0)
    return np.maximum(sign * (spot * ndtr(sign * d1)
                              - strike * np.exp(-RATE * years) * ndtr(sign * (d1 - sd))), 0.0)


def cost_of(price, spot):
    """What one buy or sell loses against the middle price, per share."""
    return COST_SHARE * price + COST_FLOOR * spot


def spread_strikes(spot, vol, dte: float, spread: dict):
    """(put sold, put bought) for a spread, from the expected move to expiry."""
    move = vol * np.sqrt(dte / 365)
    return spot * np.exp(-spread["otm"] * move), spot * np.exp(-(spread["otm"] + spread["width"]) * move)


def spread_vols(vol, spread: dict):
    """The volatility each of the two puts is priced at."""
    return vol * (1 + SKEW * spread["otm"]), vol * (1 + SKEW * (spread["otm"] + spread["width"]))


def holding(spot, strike, low, years, vol, vol_low, call) -> tuple[np.ndarray, np.ndarray]:
    """(middle value per share, cost of one trade in it) of an option, or of a sold put spread if `low` is
    given: the distance between the strikes less what closing it takes."""
    a = bs_price(spot, strike, years, vol, call)
    if low is None:
        return a, cost_of(a, spot)
    b = bs_price(spot, low, years, vol_low, False)
    return strike - low - (a - b), cost_of(a, spot) + cost_of(b, spot)


# ---- volatility ---------------------------------------------------------------------
def _features(m: Market, tf: Timeframe) -> list[np.ndarray]:
    """What the volatility index follows: swings over a short and a long window. Nights count, as they
    do for an option. It also rises when prices fall, but that is left out: real volatility does rise
    then, while in the simulations it ignores direction, so calls after a rally would be too cheap."""
    lp = np.log(m.close)
    r2 = np.diff(lp, axis=1, prepend=lp[:, :1]) ** 2
    total = np.concatenate([np.zeros((len(lp), 1)), np.cumsum(r2, axis=1)], axis=1)
    out = []
    for days in (1, 5) if tf.minutes in (5, 10) else (5, 21):
        k = days * tf.day_bars
        x = np.full(lp.shape, np.nan)
        x[:, k:] = np.log(np.maximum((total[:, k + 1:] - total[:, 1:-k]) * 252 / days, 1e-6)) / 2
        out.append(x)
    return out


@dataclass(frozen=True)
class VolModel:
    """log(VXN) as a QR regression on _features. Gives simulated paths an option volatility."""

    beta: np.ndarray
    rsquared: float

    @classmethod
    def fit(cls, stock: Stock, vol: np.ndarray) -> "VolModel":
        X = np.column_stack([np.ones(len(vol)), *(x[0] for x in _features(stock.market(), stock.tf))])
        ok = np.isfinite(X).all(axis=1) & np.isfinite(vol)
        f = fit_ols(X[ok], np.log(vol[ok]), names=("const", "short", "long"))
        return cls(np.asarray(f.beta), float(f.rsquared))

    def __call__(self, m: Market, tf: Timeframe) -> np.ndarray:
        lv = self.beta[0]
        for b, x in zip(self.beta[1:], _features(m, tf)):
            lv = lv + b * x
        return np.clip(np.exp(lv), 0.05, 2.0)


def align_vol(stock: Stock, vxn: pd.Series) -> np.ndarray:
    """The volatility index at each of the stock's bars, as last seen then. 0.23 means 23% a year."""
    v = vxn.dropna().sort_index()
    return v.reindex(stock.index, method="ffill", limit=None).to_numpy(float) / 100


# ---- trades --------------------------------------------------------------------------
def _clocks(stock: Stock) -> tuple[np.ndarray, np.ndarray]:
    """Minutes since 1970 at which each bar closes, and at which a decision made then is filled."""
    t = stock.index.to_numpy().astype("datetime64[m]").astype(float)
    if not stock.tf.intraday:
        return t + 16 * 60, np.append(t[1:], t[-1] + 1440) + 9.5 * 60
    fill = t.copy()
    nights = np.flatnonzero(stock.new_day)[1:]
    fill[nights - 1] = np.floor(t[nights] / 1440) * 1440 + 9.5 * 60
    return t, fill


@dataclass(frozen=True)
class OptionTrades:
    row: np.ndarray
    bar: np.ndarray      # bar of the decision to open
    sign: np.ndarray     # 1 a call, -1 a put
    net: np.ndarray      # (trades, exits) profit in % of the money at risk, after costs


def option_trades(stock: Stock, m: Market, vol: np.ndarray, strategy: dict, dte: int,
                  spread: dict | None = None, most: int = MOST_DAYS) -> OptionTrades:
    """Every option trade on every path, under every pair of exits. With `spread` a put spread is sold. An at-the-money option is bought
    and sold at the prices of trading.rules: the next bar's opening price, never the one that gave the
    signal. Stops and targets are checked at bar closes, so a loss can run past the stop."""
    tf, exits = stock.tf, NO_STOP if spread else EXITS
    s = clean_strategy(strategy, tf)
    if spread and s["side"] != "buy":
        raise ValueError("a put spread is only for strategies that buy")
    tr = run(s, m, tf)
    sign = np.broadcast_to(np.asarray(tr.signs(s["side"]), float), tr.row.shape)
    m = m.settled(s)
    known = np.isfinite(vol[tr.row, tr.buy])
    row, buy, sell, sign = tr.row[known], tr.buy[known], tr.sell[known], sign[known]
    sell = np.minimum(sell, buy + most * tf.day_bars)
    closes, fills = _clocks(stock)
    if s["exit"]["end_of_day"] == "close":  # filled at the closing bell, not the next morning
        fills = np.where(m._last(1), closes, fills)
    spot, call = m.fill[row, buy], sign > 0
    expiry = fills[buy] + dte * 1440
    strike, low = spread_strikes(spot, vol[row, buy], dte, spread) if spread else (spot, None)

    def price(S, V, bar):
        v, v_low = spread_vols(V, spread) if spread else (V, None)
        return holding(S, strike, low, (expiry - bar) / YEAR, v, v_low, False if spread else call)

    paid = sum(price(spot, vol[row, buy], fills[buy]))
    done = np.zeros((len(row), len(exits)), bool)
    net = np.zeros((len(row), len(exits)))
    for k in range(1, int((sell - buy).max(initial=0)) + 1):
        b = np.minimum(buy + k, sell)
        live = buy + k <= sell
        if not live.any():
            break
        S, V = m.close[row, b], vol[row, b]
        v, fee = price(S, V, closes[b])
        gain = 100 * ((v - fee) / paid - 1)
        F = m.fill[row, b]
        w, fee = price(F, V, fills[b])
        out = 100 * (np.maximum(w - fee, 0) / paid - 1)
        for j, (stop, target) in enumerate(exits):
            hit = b == sell
            hit = hit | (gain <= -stop)
            if target:
                hit = hit | (gain >= target)
            hit = hit & live & ~done[:, j]
            net[hit, j] = out[hit]
            done[:, j] |= hit
    return OptionTrades(row, buy, sign, net)


def choose_exits(tr: OptionTrades, early: np.ndarray, n_paths: int) -> np.ndarray:
    """For each path, the pair of exits that grew an account fastest on the `early` trades. Every pair
    risks RISK % of the account at its stop, and pays at most MOST_PAID % of it. Without early trades, the first pair with no target."""
    if tr.net.shape[1] == 1:
        return np.zeros(n_paths, int)
    size = np.array([min(RISK / s, MOST_PAID / 100) for s, _ in EXITS])
    growth = np.log1p(np.maximum(size * tr.net[early] / 100, -0.99))
    total = np.stack([np.bincount(tr.row[early], weights=g, minlength=n_paths) for g in growth.T])
    return np.argmax(total, axis=0)


def _graded(tr: OptionTrades, day_of: np.ndarray, n_paths: int):
    """(chosen exits per path, net % of each trade under them, its day)."""
    pick = choose_exits(tr, day_of[tr.bar] < TRAIN_FRAC * (day_of[-1] + 1), n_paths)
    return pick, tr.net[np.arange(len(tr.row)), pick[tr.row]], day_of[tr.bar]


def test_options(key: str, stock: Stock, vol: np.ndarray, n_paths: int = 1000, seed: int = 0,
                 tries: int = TRIED) -> dict:
    """Test one of the TESTERS. `stock` and `vol` (from align_vol) must hold practice days only."""
    t = TESTERS[key]
    dte, spread, most = expiry_days(key), t.get("spread"), most_days(key)
    trades = lambda m, v: option_trades(stock, m, v, t["strategy"], dte, spread, most)
    day_of = np.cumsum(stock.new_day) - 1 if stock.tf.intraday else np.arange(len(stock.index))
    real = trades(stock.market(), vol[None])
    out = {"key": key, "start": stock.dates[0], "end": stock.dates[-1], "dte": dte}
    n = len(real.row)
    if n == 0:
        return out | {"n": 0, "t": None, "net": None, "stop": 50.0, "target": 100.0, "share": None, "win_rate": None,
                      "verdict": {"label": "unsure", "why": "few"}, "p": 1.0}
    pick, net, day = _graded(real, day_of, 1)
    sc = score(net, day)
    model = VolModel.fit(stock, vol)
    fake = trades(stock.market(), model(stock.market(), stock.tf))
    _, fnet, fday = _graded(fake, day_of, 1)
    mark = score(fnet, fday).t  # the real history priced like the simulated ones
    paths = luck_paths(stock, n_paths, seed)
    sims = trades(paths, model(paths, stock.tf))
    _, snet, sday = _graded(sims, day_of, 2 * n_paths)
    luck = path_scores(snet, sims.row, sday, 2 * n_paths)
    luck = luck[np.isfinite(luck)]
    worst = min(x for x in (sc.t, mark) if np.isfinite(x)) if np.isfinite(sc.t) or np.isfinite(mark) else -9.0
    p_sim = float(np.mean(luck >= worst)) if len(luck) >= 100 else 1.0
    v = verdict(sc.mean, sc, p_sim, 100 * 2 * COST_SHARE, tries)
    if v["label"] == "works":
        # Practice days and modelled prices never prove anything, least of all for a strategy on trial.
        v |= {"label": "unsure", "why": "trial"} if t.get("trial") else {"label": "promising"}
    stop, target = (NO_STOP if spread else EXITS)[int(pick[0])]
    half = sc.bound(0.975)
    late = day >= TRAIN_FRAC * (day_of[-1] + 1)
    return out | {
        "n": n, "days": sc.days, "net": sc.mean, "half": half if np.isfinite(half) else None,
        "t": sc.t if np.isfinite(sc.t) else None, "p": max(sc.p_luck(), p_sim), "p_sim": p_sim,
        "luck_net": float(snet.mean()) if len(snet) else None,
        "win_rate": float(np.mean(net > 0)), "worst": float(net.min()), "best": float(net.max()),
        "late_net": float(net[late].mean()) if late.any() else None, "late_n": int(late.sum()),
        "beyond_stop": float(np.mean(net < -stop - 5)),
        "stop": stop, "target": target, "needed": v["needed"], "alpha": v["alpha"], "tries": tries,
        "vol_fit": model.rsquared, "verdict": {k: v.get(k) for k in ("label", "why")}}


test_options.__test__ = False


# ---- one trade, now ------------------------------------------------------------------
def odds(spot: float, strike: float, call: bool, paid: float, iv: float, sigma: float, stop: float,
         target: float | None, steps_today: int, days: int, dte: float, night_share: float,
         close_last_night: bool = False, n: int = 4000, seed: int = 0, low: float | None = None,
         iv_low: float | None = None) -> dict:
    """If the strategy knows nothing, how does this very trade end? QQQ follows GBM with no drift and
    its recent volatility: `steps_today` 5-minute steps, then `days` nights each followed by a full day.
    With close_last_night it is sold at the open after the last night. The stop is checked at every step."""
    var = sigma**2 / 252
    sd, mins = [np.sqrt(var * (1 - night_share) / 78)] * steps_today, [5.0] * steps_today
    for d in range(days):
        sd.append(np.sqrt(var * night_share)), mins.append(1440.0 * 365 / 252 - 390)
        if not (close_last_night and d == days - 1):
            sd += [np.sqrt(var * (1 - night_share) / 78)] * 78
            mins += [5.0] * 78
    sd, left = np.array(sd or [1e-9]), dte * 1440 - np.cumsum(mins or [5.0])
    z = np.random.default_rng(seed).standard_normal((n // 2, len(sd)))
    lp = np.cumsum(np.concatenate([z, -z]) * sd - sd**2 / 2, axis=1)
    S = spot * np.exp(lp)
    v, fee = holding(S, strike, low, left / YEAR, iv, iv_low, call)
    gain = 100 * (np.maximum(v - fee, 0) / paid - 1)
    hit = np.zeros(gain.shape, bool)
    hit[:, -1] = True
    hit |= gain <= -stop
    if target:
        hit |= gain >= target
    end = gain[np.arange(len(gain)), np.argmax(hit, axis=1)]
    return {"target": float(np.mean(end >= target)) if target else None,
            "stop": float(np.mean(end <= -stop)),
            "profit": float(np.mean(end > 0)), "average": float(end.mean())}


def size(account: float, risk: float, paid: float, stop: float) -> dict:
    """How many contracts (100 shares each) lose at most `risk` % of the account at the stop, and cost at
    most MOST_PAID % of it."""
    one = 100 * paid
    at_stop = one * stop / 100
    n = int(min(account * risk / 100 / at_stop, account * MOST_PAID / 100 / one))
    return {"contracts": n, "one_costs": one, "one_risks": at_stop, "allowed": account * risk / 100,
            "most_paid": account * MOST_PAID / 100, "needs": max(at_stop / risk, one / MOST_PAID) * 100}


__all__ = ["EXITS", "OptionTrades", "RISK", "VolModel", "align_vol", "bs_price", "choose_exits", "cost_of", "odds",
           "option_trades", "size", "test_options"]
