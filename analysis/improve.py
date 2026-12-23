"""Refine a short-timeframe rule in rounds until there are enough trades to judge it.

Each round uses simulated GBM paths, and every decision is confirmed on paths it was not made
on:

  1. learn     One short-term pattern is estimated for all stocks together (QR regression of
               each standardized return on past ones), because one stock alone is too noisy.
               It is shrunk toward zero when it looks like noise. Each stock keeps its own
               volatility pattern. These are the simulation.HistoryModel paths to trade on.
  2. tune      Every setting in the grid is compared on simulated trades after costs.
  3. refine    The profit of every trade is regressed (QR) on what was known when it was
               opened: size of the move, volatility, time of day, the day's trend. If that
               explains the profits, the trades it says are poor are dropped, and the change
               is kept only if it also helps on fresh paths. Repeat until nothing helps.
  4. measure   Fresh paths are added until there are enough trades to detect an edge of
               TARGET_BPS per trade (needed_trades).

Simulated paths only contain the pattern step 1 could measure. So a second version of each
rule goes through steps 2 and 3 on the real learning period itself (refine_on_history), which
can pick up patterns the simulator does not have, at the price of far fewer trades.

All versions then face real prices in two steps: a check period, and an exam period that is
looked at once, for the best rule only, and only if that rule made money beyond luck in the
check period. Otherwise the exam days stay unused, for a better idea to be tested on.

With volume, step 1 also learns whether a move carries on or reverses depending on how heavy
the trading behind it was, the simulated paths carry volume too, step 2 also tries trading only
on heavy or only on light volume, and step 3 can filter on it.

forecast_test() is a stronger attempt on the same split: a QR forecast from more inputs, which
trades only when it predicts more than the cost.

Real trades overlap in time: 400 stocks falling together are closer to one event than to 400.
All real t statistics therefore treat a day, not a trade, as the independent unit.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats

from regression import fit_ols
from simulation import (BAR_MINUTES, BARS_PER_DAY, DT, HistoryModel, bar_slots, bars_for,
                        fit_shape, fit_volume, relative_volume, signal_features, simulate_history)
from trading import Sessions, move_score
from trading.strategies import entry_signal, hold_after, last_signal, trailing_std
from trading.tune import param_grid

TARGET_BPS = 2.0  # GUESS: smallest profit per trade, after costs, worth finding
ALPHA, POWER = 0.05, 0.80
ENTRIES = [1.0, 1.5, 2.0, 2.5, 3.5]
MIN_RATE = 0.2  # GUESS: a rule must trade each stock at least once a week, or the real data
                # could never supply enough trades to judge it
# GUESS: what counts as heavy or light trading, as log(volume / usual at that time of day).
VOLUME_STARTS = ((), (("volume", ">", 0.4),), (("volume", "<", 0.0),))
CONDITIONS = ("size", "vol_level", "vol_ratio", "clock", "day_move")


@dataclass(frozen=True)
class Spec:
    """One time scale. All lengths are in bars."""

    name: str
    minutes: int
    day_bars: int
    dt: float
    windows: tuple[int, ...]  # past moves the learned pattern may use
    vol_bars: int             # what counts as normal volatility
    short_bars: int           # recent volatility, for vol_ratio
    flat_bars: int            # last bars of the day with no position
    smooth: int
    grid: tuple
    sim_days: int


INTRADAY_SPEC = Spec("intraday", BAR_MINUTES, BARS_PER_DAY, DT, (1, bars_for(30), bars_for(60)),
                     BARS_PER_DAY, bars_for(60), 2, 2 * bars_for(10) + 1,
                     tuple(param_grid(lookback=sorted({bars_for(m) for m in (5, 15, 30, 60)}),
                                      entry=ENTRIES, hold=sorted({bars_for(m) for m in
                                                                  (5, 15, 30, 60, 120)}))), 12)
# Yahoo keeps ~3 years of hourly bars against 60 days of 5-minute ones: far more trades.
HOURLY_SPEC = Spec("hourly", 60, 7, 1 / (252 * 7), (1, 2, 7), 35, 7, 1, 1,
                   tuple(param_grid(lookback=[1, 2, 3], entry=ENTRIES, hold=[1, 2, 3, 6])), 130)


@dataclass(frozen=True)
class Rule:
    strategy: str   # "reversion" or "breakout"
    lookback: int
    entry: float
    hold: int
    gates: tuple[tuple[str, str, float], ...] = ()  # (condition, ">" or "<", threshold)

    def text(self, spec: Spec) -> str:
        what = "fall" if self.strategy == "reversion" else "rise"
        t = (f"buy after a {what} of {self.entry:g}+ normal moves over {self.lookback * spec.minutes}"
             f" min, hold {self.hold * spec.minutes} min")
        for c, op, v in self.gates:
            if c == "volume":
                t += f", only on {'over' if op == '>' else 'under'} {np.exp(v):.2g}x usual volume"
            else:
                t += f", only if {c} {op} {v:.3g}"
        return t


@dataclass(frozen=True)
class Grade:
    n: int
    mean: float      # bp per trade
    se: float        # allowing for overlap within a cluster
    sd: float
    clusters: int

    @property
    def t(self) -> float:
        return self.mean / self.se if self.se > 0 else 0.0

    @property
    def deff(self) -> float:
        """How many overlapping trades carry the information of one independent trade."""
        return max(1.0, self.n * self.se**2 / self.sd**2) if self.sd > 0 else 1.0

    def needed(self, edge: float = TARGET_BPS) -> int:
        return needed_trades(self.sd, edge, self.deff)

    def verdict(self, edge: float = TARGET_BPS) -> str:
        z = stats.norm.ppf(1 - ALPHA)
        if self.t > z:
            return "makes money"
        return "ruled out" if self.mean + z * self.se < edge else "too few trades"

    def detectable(self) -> float:
        """Smallest true edge this many trades would reveal with 80% probability."""
        return (stats.norm.ppf(1 - ALPHA) + stats.norm.ppf(POWER)) * self.se


def needed_trades(sd: float, edge: float, deff: float = 1.0) -> int:
    """Trades needed to detect `edge` with a one-sided 5% test and 80% power."""
    z = stats.norm.ppf(1 - ALPHA) + stats.norm.ppf(POWER)
    return int(np.ceil(deff * (z * sd / edge) ** 2))


def cluster_ols(X, y, groups) -> tuple[np.ndarray, np.ndarray]:
    """(beta, covariance): QR least squares with errors correlated within each group."""
    beta = np.asarray(fit_ols(X, y).beta)
    e = y - X @ beta
    _, g = np.unique(groups, return_inverse=True)
    G = g.max() + 1
    S = np.stack([np.bincount(g, weights=X[:, j] * e, minlength=G) for j in range(X.shape[1])], 1)
    R = np.linalg.qr(X, mode="r")
    bread = np.linalg.inv(R.T @ R)
    return beta, bread @ (S.T @ S) @ bread * G / max(G - 1, 1)


def wald(beta, V, G) -> tuple[float, float]:
    """F statistic and p-value that all of beta is zero."""
    F = float(beta @ np.linalg.solve(V, beta)) / len(beta)
    return F, float(stats.f.sf(F, len(beta), max(G - 1, 1)))


def grade_trades(net, groups) -> Grade:
    n = len(net)
    if n < 2 or len(np.unique(groups)) < 2:
        return Grade(n, float(np.mean(net)) if n else 0.0, float("inf"), 0.0, len(np.unique(groups)))
    b, V = cluster_ols(np.ones((n, 1)), net, groups)
    return Grade(n, float(b[0]), float(np.sqrt(V[0, 0])), float(np.std(net, ddof=1)),
                 len(np.unique(groups)))


# ---- trades ---------------------------------------------------------------------
@dataclass(frozen=True)
class Panel:
    """Paths on one bar calendar. Rows are paths (stocks or simulations)."""

    price: np.ndarray      # (n, T) closes with overnight moves removed; signals use these
    fill: np.ndarray       # (n, T) log price at which a decision made at bar t is traded
    slots: np.ndarray
    new_day: np.ndarray
    group: np.ndarray      # (n, T) independent unit of each trade opened at bar t
    hedge: np.ndarray | None = None  # (n, T) log market fill price times each stock's beta
    volume: np.ndarray | None = None  # (n, T) relative volume
    only: np.ndarray | None = None   # (T,) if given, only trades opened on these bars count

    def sessions(self, spec: Spec) -> Sessions:
        T = len(self.slots)
        first = np.flatnonzero(self.new_day)
        k = np.cumsum(self.new_day) - 1
        end = np.append(first[1:], T)[k]
        return Sessions(first[k], np.arange(T) >= end - spec.flat_bars)


def trailing_mean(x: np.ndarray, w: int) -> np.ndarray:
    """Mean of the last w values ending at each bar; NaN where any is missing."""
    bad = ~np.isfinite(x)
    c = np.cumsum(np.pad(np.where(bad, 0.0, x), ((0, 0), (1, 0))), axis=1)
    b = np.cumsum(np.pad(bad, ((0, 0), (1, 0))), axis=1)
    out = np.full(x.shape, np.nan)
    out[:, w - 1:] = np.where(b[:, w:] == b[:, :-w], (c[:, w:] - c[:, :-w]) / w, np.nan)
    return out


def conditions(p: Panel, lookback: int, spec: Spec, score=None) -> dict[str, np.ndarray]:
    """What is known at each bar and might separate good trades from bad ones."""
    lp = np.log(p.price)
    r = np.diff(lp, axis=1)
    pad = lambda x: np.pad(x, ((0, 0), (1, 0)), constant_values=np.nan)
    long_, short = pad(trailing_std(r, spec.vol_bars)), pad(trailing_std(r, spec.short_bars))
    day = np.full(lp.shape, np.nan)
    day[:, spec.day_bars:] = lp[:, spec.day_bars:] - lp[:, :-spec.day_bars]
    score = move_score(p.price, lookback, spec.vol_bars) if score is None else score
    with np.errstate(divide="ignore", invalid="ignore"):
        out = {"size": np.abs(score), "vol_level": 1e4 * long_, "vol_ratio": short / long_,
                "clock": np.broadcast_to(p.slots / spec.day_bars, lp.shape),
                "day_move": day / (long_ * np.sqrt(spec.day_bars))}
    if p.volume is not None:
        out["volume"] = trailing_mean(p.volume, lookback)
    return out


def find_trades(p: Panel, rule: Rule, spec: Spec, cost: float, score=None, conds=None,
                with_conditions: bool = False) -> dict[str, np.ndarray]:
    """Every round trip. net is in bp after `cost` bp per round trip."""
    sess = p.sessions(spec)
    score = move_score(p.price, rule.lookback, spec.vol_bars) if score is None else score
    signal = entry_signal(score, rule.strategy, rule.entry)
    if (rule.gates or with_conditions) and conds is None:
        conds = conditions(p, rule.lookback, spec, score)
    for c, op, v in rule.gates:
        with np.errstate(invalid="ignore"):
            signal = signal & (conds[c] > v if op == ">" else conds[c] < v)
    pos = hold_after(last_signal(signal, sess), rule.hold, sess)
    d = np.diff(pos, axis=1, prepend=0.0)
    row, buy = np.nonzero(d > 0)
    row2, sell = np.nonzero(d < 0)  # same order: every trade is closed the day it is opened
    assert np.array_equal(row, row2)
    if p.only is not None:
        k = p.only[buy]
        row, buy, sell = row[k], buy[k], sell[k]
    move = p.fill[row, sell] - p.fill[row, buy]
    out = {"row": row, "buy": buy, "sell": sell, "net": 1e4 * np.expm1(move) - cost,
           "group": p.group[row, buy]}
    if p.hedge is not None:
        out["excess"] = out["net"] - 1e4 * np.expm1(p.hedge[row, sell] - p.hedge[row, buy])
    if with_conditions:
        out["names"] = tuple(conds)
        out["X"] = np.column_stack([conds[c][row, buy] for c in conds])
    return out


def profit(tr: dict) -> np.ndarray:
    """What a rule is judged on: profit beyond the market's move where that is known."""
    return tr.get("excess", tr["net"])


# ---- learning the pattern and simulating it ---------------------------------------
@dataclass(frozen=True)
class Pattern:
    models: list[HistoryModel]
    coef: np.ndarray
    t: np.ndarray
    p_value: float
    shrink: float
    n: int


def learn(price: np.ndarray, slots, new_day, spec: Spec, volume=None) -> Pattern:
    """Estimate the pooled pattern and one HistoryModel per stock from real prices, and from
    relative volume if given."""
    day = np.cumsum(new_day)
    shapes = [fit_shape(p, slots, new_day, spec.dt, spec.day_bars, spec.smooth) for p in price]
    X = [signal_features(s.y, spec.windows, big=True) for s in shapes]
    vols = [None] * len(shapes)
    if volume is not None:
        vols = [fit_volume(v, s.y, s.kept) for v, s in zip(volume, shapes)]
        heavy = [trailing_mean(volume, w) for w in spec.windows]
        # volume over the same bars as each past move, up to the bar before the one predicted
        X = [np.column_stack([x] + [x[:, j] * heavy[j][i][s.kept - 1]
                                    for j in range(len(spec.windows))])
             for i, (x, s) in enumerate(zip(X, shapes))]
    keep = [np.isfinite(x).all(axis=1) for x in X]
    XX = np.vstack([x[k] for x, k in zip(X, keep)])
    yy = np.concatenate([s.y[k] for s, k in zip(shapes, keep)])
    gg = np.concatenate([day[s.kept][k] for s, k in zip(shapes, keep)])
    A = np.column_stack([np.ones(len(yy)), XX])
    b, V = cluster_ols(A, yy, gg)
    F, pv = wald(b[1:], V[1:, 1:], len(np.unique(gg)))
    shrink = max(0.0, 1.0 - 1.0 / F) if F > 0 else 0.0
    t = b[1:] / np.sqrt(np.diag(V)[1:])
    models = []
    for s, x, k, v in zip(shapes, X, keep, vols):
        e = s.y[k] - x[k] @ b[1:]
        models.append(HistoryModel(s.mu, s.sigma, s.season, s.a, s.b, (e - e.mean()) / e.std(),
                                   shrink * b[1:], b[1:], t, pv, shrink, spec.windows, v))
    return Pattern(models, b[1:], t, pv, shrink, len(yy))


def simulate(models, spec: Spec, seed, n_paths: int = 1600) -> Panel:
    each = max(1, round(n_paths / len(models)))
    slot = np.tile(np.arange(spec.day_bars), spec.sim_days)
    new_day = slot == 0
    has_volume = models[0].volume is not None
    runs = [simulate_history(m, 100.0, slot, new_day, each, seed=[*seed, i], signal=True, mu=0.0,
                             dt=spec.dt, with_volume=has_volume) for i, m in enumerate(models)]
    P = np.vstack([r[0] for r in runs] if has_volume else runs)
    V = np.vstack([r[1] for r in runs]) if has_volume else None
    group = np.broadcast_to(np.arange(len(P))[:, None], P.shape)
    return Panel(P, np.log(P), slot, new_day, group, volume=V)


# ---- the loop ----------------------------------------------------------------------
def trade_floor(p: Panel) -> float:
    days = p.new_day.sum() if p.only is None else (p.new_day & p.only).sum()
    return MIN_RATE * days * len(p.price)


def tune_rule(p: Panel, strategy: str, spec: Spec, cost: float) -> tuple[Rule, Grade]:
    """Setting with the strongest total result: mean profit against its uncertainty."""
    floor = trade_floor(p)
    best = None
    for lb in sorted({g["lookback"] for g in spec.grid}):
        score = move_score(p.price, lb, spec.vol_bars)
        conds = None if p.volume is None else {"volume": trailing_mean(p.volume, lb)}
        starts = ((),) if p.volume is None else VOLUME_STARTS
        for g, gates in ((g, s) for g in spec.grid if g["lookback"] == lb for s in starts):
            rule = Rule(strategy, **g, gates=gates)
            tr = find_trades(p, rule, spec, cost, score, conds)
            gr = grade_trades(profit(tr), tr["group"])
            if gr.n >= floor and (best is None or gr.t > best[1].t):
                best = (rule, gr)
    if best is None:
        raise ValueError("no setting made enough trades")
    return best


def propose_gate(tr: dict, floor: float = 100) -> tuple[tuple[str, str, float] | None, dict]:
    """Regress trade profits on entry conditions; return the best single filter it suggests
    that still leaves `floor` trades."""
    X, y, g = tr["X"], profit(tr), tr["group"]
    every = tr.get("names", CONDITIONS)
    ok = np.isfinite(X).all(axis=1)
    X, y, g = X[ok], y[ok], g[ok]
    if len(y) < 200:
        return None, {"n": int(len(y)), "note": "too few trades"}
    Z = (X - X.mean(axis=0)) / np.maximum(X.std(axis=0), 1e-12)
    use = X.std(axis=0) > 1e-9
    b, V = cluster_ols(np.column_stack([np.ones(len(y)), Z[:, use]]), y, g)
    F, p = wald(b[1:], V[1:, 1:], len(np.unique(g)))
    names = [c for c, u in zip(every, use) if u]
    t = b[1:] / np.sqrt(np.diag(V)[1:])
    info = {"n": int(len(y)), "f_pvalue": p, "bps_per_sd": dict(zip(names, b[1:].round(3).tolist())),
            "t": dict(zip(names, t.round(2).tolist()))}
    if p >= ALPHA:
        return None, info
    base, best = grade_trades(y, g).t, None
    for c, tc in zip(names, t):
        if abs(tc) < 1.96:
            continue
        x = X[:, every.index(c)]
        for q in (0.25, 0.5, 0.75):
            v = float(np.quantile(x, q))
            keep = x > v if tc > 0 else x < v
            if keep.sum() < floor:
                continue
            gr = grade_trades(y[keep], g[keep])
            if gr.t > base and (best is None or gr.t > best[1]):
                best = ((c, ">" if tc > 0 else "<", v), gr.t)
    return (best[0] if best else None), info


def _tune_and_gate(fresh, strategy: str, spec: Spec, cost: float, max_rounds: int):
    """Tune, then add filters one at a time. fresh() returns prices to work on, new each call."""
    rule, first = tune_rule(fresh(), strategy, spec, cost)
    log = [{"step": "tune", "rule": rule.text(spec), "mean": first.mean, "t": first.t, "n": first.n}]
    for _ in range(max_rounds):
        work = fresh()
        tr = find_trades(work, rule, spec, cost, with_conditions=True)
        gate, info = propose_gate(tr, max(100, trade_floor(work)))
        if gate is None:
            log.append({"step": "stop", "why": "residuals show nothing more to use", **info})
            break
        new = replace(rule, gates=rule.gates + (gate,))
        p = fresh()
        old_tr, new_tr = find_trades(p, rule, spec, cost), find_trades(p, new, spec, cost)
        a, b = (grade_trades(profit(x), x["group"]) for x in (old_tr, new_tr))
        # One regression on both sets of trades: does the filter raise the average profit?
        y = np.concatenate([profit(old_tr), profit(new_tr)])
        d = np.concatenate([np.zeros(a.n), np.ones(b.n)])
        gain_t = 0.0
        if b.n >= 30:
            c, V = cluster_ols(np.column_stack([np.ones(len(y)), d]), y,
                               np.concatenate([old_tr["group"], new_tr["group"]]))
            gain_t = float(c[1] / np.sqrt(V[1, 1]))
        keep = bool(gain_t > 1.96 and b.t > a.t)
        log.append({"step": "gate", "gate": list(gate), "kept": keep, "before": a.mean,
                    "after": b.mean, "gain_t": gain_t, "trades_before": a.n, "trades_after": b.n,
                    **info})
        if not keep:
            break
        rule = new
    return rule, log


def refine_on_history(p: Panel, strategy: str, spec: Spec, cost: float,
                      max_rounds: int = 3) -> tuple[Rule, list]:
    """Steps 2 and 3 on real prices. Weeks are dealt in turn into two halves: one suggests
    each change, the other has to confirm it."""
    day = np.cumsum(p.new_day) - 1
    half = (day // 5) % 2
    turn = iter([0] + [0, 1] * max_rounds)  # tune; then suggest, confirm; suggest, confirm...
    return _tune_and_gate(lambda: replace(p, only=half == next(turn)), strategy, spec, cost,
                          max_rounds)


def refine_rule(models, strategy: str, spec: Spec, cost: float, seed: int = 0,
                max_rounds: int = 5, max_batches: int = 12) -> dict:
    """Steps 2 to 4. Returns the rule, its simulated grade and a log of every round."""
    batch = iter(range(10_000))
    fresh = lambda: simulate(models, spec, (seed, next(batch)))
    rule, log = _tune_and_gate(fresh, strategy, spec, cost, max_rounds)
    nets, groups, k = [], [], 0
    while True:
        tr = find_trades(fresh(), rule, spec, cost)
        nets.append(tr["net"])
        groups.append(tr["group"] + 1_000_000 * k)
        k += 1
        g = grade_trades(np.concatenate(nets), np.concatenate(groups))
        if g.n >= g.needed() or k >= max_batches:
            break
    return {"rule": rule, "sim": g, "log": log, "enough": g.n >= g.needed(),
            "approved": bool(g.t > stats.norm.ppf(1 - ALPHA) and np.any(models[0].signal != 0))}


# ---- real prices --------------------------------------------------------------------
def aligned_volume(volumes: dict[str, pd.Series], C: pd.DataFrame, slots) -> np.ndarray:
    """(stocks, bars) relative volume on the calendar aligned() settled on."""
    V = pd.DataFrame(volumes).reindex(index=C.index, columns=C.columns)
    return np.array([relative_volume(V[c], slots) for c in V])


def aligned(closes: dict[str, pd.Series], opens: dict[str, pd.Series], spec: Spec):
    """Closes and next-bar fill prices on one calendar. Bars missing for over 10% of the
    stocks are dropped; single gaps are filled with the previous price."""
    C, O = pd.DataFrame(closes), pd.DataFrame(opens)
    good = C.notna().mean(axis=1) > 0.9
    C, O = C[good].ffill().bfill(), O.reindex(C.index)[good]
    slots, new_day = bar_slots(C.index, spec.minutes, spec.day_bars)
    # A decision at bar t trades at the next bar's first price; at the day's last bar, at its
    # own close.
    last = np.append(new_day[1:], True)
    F = O.shift(-1)
    F.loc[last] = C.loc[last]
    F = F.fillna(C)
    return C, F, slots, new_day


def real_panels(C: pd.DataFrame, F: pd.DataFrame, slots, new_day, learn_rows) -> dict[str, Panel]:
    """"raw": the stocks themselves, with a market hedge used only for measuring.
    "relative": each stock against beta times the average stock, a pair that can be traded."""
    lc = np.log(C.to_numpy(float)).T
    lf = np.log(F.to_numpy(float)).T
    r = np.diff(lc, axis=1, prepend=lc[:, :1])
    r[:, new_day] = 0.0
    slip = lf - lc                      # fill against the close it was decided on
    m, m_slip = r.mean(axis=0), slip.mean(axis=0)
    use = learn_rows & ~new_day
    beta = np.array([fit_ols(np.column_stack([np.ones(use.sum()), m[use]]), x[use]).beta[1]
                     for x in r])[:, None]
    lp, lm = np.cumsum(r, axis=1), np.cumsum(m)
    group = np.broadcast_to(np.cumsum(new_day), lp.shape)
    hedge = beta * (lm + m_slip)
    raw = Panel(100 * np.exp(lp), lp + slip, slots, new_day, group, hedge)
    rel = lp - beta * lm
    return {"raw": raw, "relative": Panel(100 * np.exp(rel), lp + slip - hedge, slots, new_day, group)}


def window(p: Panel, start: int, stop: int, rows=slice(None)) -> Panel:
    """Bars [start, stop) of some paths; start and stop must be day boundaries."""
    cut = lambda x: None if x is None else x[rows][:, start:stop]
    return Panel(cut(p.price), cut(p.fill), p.slots[start:stop], p.new_day[start:stop],
                 cut(p.group), cut(p.hedge), cut(p.volume))


def period(p: Panel, start: int, stop: int, rows=slice(None)) -> Panel:
    """Count only trades opened in bars [start, stop). Earlier prices stay, to warm up on."""
    q = window(p, 0, stop, rows)
    return replace(q, only=np.arange(stop) >= start)


def real_grade(p: Panel, rule: Rule, spec: Spec, cost: float) -> dict:
    """Grade on real prices: "net" as traded, "excess" beyond the market's move."""
    tr = find_trades(p, rule, spec, cost)
    net, g = tr["net"], tr["group"]
    return {"net": grade_trades(net, g), "excess": grade_trades(profit(tr), g),
            "win_rate": float(np.mean(net > 0)) if len(net) else float("nan")}


# ---- a stronger version: trade only when a forecast beats the cost -------------------------
def forecast_inputs(p: Panel, market: np.ndarray, spec: Spec) -> tuple[np.ndarray, np.ndarray]:
    """(features, volatility). Everything known at each bar that might predict the next moves:
    the stock's own recent moves (and again if big), the market's, the move at this time of day
    yesterday and over five days, for 5-minute bars the day so far, and if the panel has it,
    volume and each own move times its volume. All in volatility units."""
    lp, D = np.log(p.price), spec.day_bars
    r = np.diff(lp, axis=1, prepend=lp[:, :1])
    sd = np.pad(trailing_std(r[:, 1:], spec.vol_bars), ((0, 0), (1, 0)), constant_values=np.nan)
    sd = np.where(sd > 0, sd, np.nan)

    def move(x, k):
        m = np.full(lp.shape, np.nan)
        m[:, k:] = x[..., k:] - x[..., :-k]
        return m / (sd * np.sqrt(k))

    same_time = []  # the return this bar's successor had k days ago
    for k in range(1, 6):
        m = np.full(lp.shape, np.nan)
        m[:, D * k - 1:] = r[:, : lp.shape[1] - D * k + 1]
        same_time.append(m / sd)
    own = [move(lp, k) for k in spec.windows]
    X = own + [np.where(np.abs(x) > 2, x, 0 * x) for x in own]
    X += [move(np.cumsum(market), k) for k in spec.windows]
    X += [same_time[0], np.mean(same_time, axis=0)]
    if p.volume is not None:
        heavy = [trailing_mean(p.volume, k) for k in spec.windows]
        X += [heavy[-1]] + [x * v for x, v in zip(own, heavy)]
    if D > 20:
        so_far = (lp - lp[:, p.sessions(spec).start]) / (sd * np.sqrt(D))
        X += [so_far, so_far * (p.slots >= 0.75 * D), own[0] * (p.slots < 0.2 * D)]
    return np.stack(X, axis=2), sd


def forecast_test(p: Panel, market: np.ndarray, spec: Spec, cost: float, hold: int,
                  learn_to: int, check_to: int) -> dict:
    """Fit a QR forecast of the next `hold` bars' profit on bars before learn_to, then grade
    it on [learn_to, check_to): all bars it calls positive, and those it says beat the cost."""
    X, sd = forecast_inputs(p, market, spec)
    sess, T = p.sessions(spec), X.shape[1]
    t = np.arange(T)
    first = np.flatnonzero(p.new_day)
    day_end = np.append(first[1:], T)[np.cumsum(p.new_day) - 1] - spec.flat_bars
    exit_ = np.minimum(t + hold, day_end)
    y = 1e4 * (p.fill[:, exit_] - p.fill)
    if p.hedge is not None:
        y = y - 1e4 * (p.hedge[:, exit_] - p.hedge)
    ok = np.isfinite(X).all(axis=2) & ~sess.flat
    fit = ok & (exit_ < learn_to)
    A = np.column_stack([np.ones(fit.sum()), X[fit]])
    b, V = cluster_ols(A, y[fit] / (1e4 * sd[fit]), p.group[fit])
    F, pv = wald(b[1:], V[1:, 1:], len(np.unique(p.group[fit])))
    f = 1e4 * sd * (b[0] + X @ b[1:])
    test = ok & (t >= learn_to) & (exit_ < check_to)
    out = {"hold": hold * spec.minutes, "f_pvalue": pv, "cost": cost}
    for name, s in (("positive", test & (f > 0)), ("beats_cost", test & (f > cost))):
        g = grade_trades(y[s], p.group[s])
        out[name] = {"n": g.n, "gross": g.mean, "t": g.t}
    return out
