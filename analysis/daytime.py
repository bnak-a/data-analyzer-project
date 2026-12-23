"""Once-a-day strategies: different ideas from the bar-by-bar rules, judged on ~3 years.

The rules in trading/strategies.py act on any 5-minute bar, so only 60 days of prices can
judge them. The ideas here decide at one fixed time of day (10:30, 11:30, ... 15:30) and close
the same day. The 5-minute close at 10:30 is also the hourly close at 10:30, so a strategy that
runs on 5-minute bars can be tested on hourly history, which reaches back about 3 years.

Each idea scores every stock at the decision time (IDEAS below). The strategy buys the stocks at
one end of the ranking and sells short the same number at the other end, so the market's own move
cancels out. "market" is the exception: it trades the average stock, up or down.

Steps, repeated every REFIT days using only days already past (walk-forward):

  1. learn     QR regression, for each hour of the day, of every stock's next move on its score.
               Errors are clustered by day. Shrunk toward zero when it looks like noise.
  2. simulate  GBM markets with no edge: all stocks together, each with its own volatility
               pattern, sharing market and sector shocks (simulate_market). The learned pattern
               is added to them.
  3. refine    Trade every setting on those markets: when to open, when to close, how many
               stocks. Keep the one with the best profit after costs.
  4. residuals The profits of the real past trades are regressed (QR) on what was known when they
               were opened. A filter it suggests is kept only if other weeks confirm it.
  5. trade     The next REFIT days, which nothing above has seen.

With a dozen ideas the best one looks good by luck alone. luck() measures how good: it runs all
of the above on simulated markets that have no edge at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from analysis.improve import (ALPHA, POWER, Grade, cluster_ols, grade_trades, propose_gate, wald)
from simulation import fit_shape, relative_volume
from simulation.history import H_MAX

MARKS = ("10:30", "11:30", "12:30", "13:30", "14:30", "15:30", "16:00")
M = len(MARKS)
DECIDE = M - 1            # the last mark can only close a trade
DT = 1 / (252 * M)
COST = 2.0                # GUESS: bp per position, opening and closing it
SHARES = (0.05, 0.1, 0.2)  # GUESS: share of the stocks bought, and sold short
THRESHOLDS = (0.0, 0.5, 1.0)  # GUESS: for "market": how big its move so far must be
VOL_DAYS = 20             # GUESS: what counts as a stock's normal day
WARM, REFIT = 120, 60     # GUESS: days before the first trade, days between refits
PEERS = 10                # GUESS: how many similar stocks to compare with

IDEAS = {
    "gap": "overnight jump",
    "first hour": "move from 9:30 to 10:30",
    "first hour, volume": "move from 9:30 to 10:30, times how heavy its trading was",
    "yesterday": "yesterday's open-to-close move",
    "yesterday's last hour": "yesterday's move from 14:30 to the close",
    "five days": "move over the last five days",
    "day so far": "move since today's open",
    "peers": "how far it trails the 10 stocks most like it today",
    "same hour": "average move in the coming hour on the last five days",
    "breakout": "how far it is outside its 9:30 to 10:30 range",
    "market": "the average stock's move since the open, traded on the average stock",
    "combined": "QR forecast from all of the above",
}
SINGLE = [i for i in IDEAS if i not in ("market", "combined")]


@dataclass(frozen=True)
class Cube:
    """Prices by stock, day and mark, as logs."""

    names: tuple[str, ...]
    days: tuple[str, ...]
    open: np.ndarray    # (S, D) 9:30
    close: np.ndarray   # (S, D, M) last price at each mark
    fill: np.ndarray    # (S, D, M) next traded price after it: what a decision there really gets
    volume: np.ndarray  # (S, D, M) relative volume


def build_cube(opens: dict, closes: dict, volumes: dict, stop=None) -> Cube:
    """From hourly Series stamped at each bar's end. Days without all marks (half days) are left
    out, as are stocks missing over 5% of the bars; single gaps repeat the last price. `stop`
    cuts the list of days before anything is computed from them."""
    C, O, V = (pd.DataFrame(x) for x in (closes, opens, volumes))
    clock = C.index.strftime("%H:%M")
    C = C[np.isin(clock, MARKS) & (C.notna().mean(axis=1) > 0.8)]
    full = C.groupby(C.index.normalize()).size()
    C = C[C.index.normalize().isin(full.index[full == M][:stop])]
    C = C.loc[:, C.notna().mean() > 0.95]
    O, V = O.reindex(index=C.index, columns=C.columns), V.reindex(index=C.index, columns=C.columns)
    C = C.ffill().bfill()
    shape = lambda F: np.log(F.to_numpy(float)).T.reshape(len(C.columns), -1, M)
    c, o = shape(C), shape(O.fillna(C))
    fill = np.concatenate([o[:, :, 1:], c[:, :, -1:]], axis=2)
    slots = np.tile(np.arange(M), c.shape[1])
    vol = np.array([relative_volume(V[t].fillna(0.0), slots) for t in C.columns])
    return Cube(tuple(C.columns), tuple(str(d)[:10] for d in C.index[::M]), o[:, :, 0], c, fill,
                np.nan_to_num(vol).reshape(c.shape))


# ---- what each idea looks at -----------------------------------------------------------
def _shift(x: np.ndarray, k: int = 1) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    out[:, k:] = x[:, :-k]
    return out


def day_volatility(cube: Cube) -> np.ndarray:
    """(S, D) size of a normal open-to-close move over the VOL_DAYS days before each day."""
    x2 = (cube.close[:, :, -1] - cube.open) ** 2
    c = np.cumsum(np.pad(x2, ((0, 0), (1, 0))), axis=1)
    out = np.full(x2.shape, np.nan)
    out[:, VOL_DAYS:] = np.sqrt((c[:, VOL_DAYS:-1] - c[:, :-VOL_DAYS - 1]) / VOL_DAYS)
    return np.maximum(out, 1e-4)


def find_peers(cube: Cube, days: int = WARM) -> np.ndarray:
    """(S, PEERS) the stocks whose hourly moves, beyond the market's, were most alike."""
    p = np.concatenate([cube.open[:, :days, None], cube.close[:, :days]], axis=2)
    r = np.diff(p, axis=2).reshape(len(p), -1)
    r = r - r.mean(axis=0)
    c = np.nan_to_num(np.corrcoef(r))
    np.fill_diagonal(c, -np.inf)
    return np.argsort(-c, axis=1)[:, :min(PEERS, len(p) - 1)]


def scores(cube: Cube) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(score per idea, volatility). Scores are (S, D, DECIDE) in units of each stock's normal
    day and use nothing later than the mark they belong to. All but "market" and "breakout" are
    measured against the average stock."""
    o, c, sd = cube.open, cube.close[:, :, :DECIDE], day_volatility(cube)
    last = cube.close[:, :, -1]
    every = lambda x: np.repeat(x[:, :, None], DECIDE, axis=2)
    versus = lambda x: x - x.mean(axis=0)
    first = (cube.close[:, :, 0] - o) / sd
    so_far = (c - o[:, :, None]) / sd[:, :, None]
    # move from each mark to the next one, averaged over the five days before today
    step = np.diff(cube.close, axis=2)
    same = np.mean([_shift(step, k) for k in range(1, 6)], axis=0) / sd[:, :, None]
    rel = versus(so_far)
    peers = find_peers(cube)
    low = np.minimum(o, cube.close[:, :, 0])[:, :, None]
    high = np.maximum(o, cube.close[:, :, 0])[:, :, None]
    beyond = (np.maximum(c - high, 0) + np.minimum(c - low, 0)) / sd[:, :, None]
    out = {
        "gap": every(versus((o - _shift(last)) / sd)),
        "first hour": every(versus(first)),
        "first hour, volume": every(versus(first) * cube.volume[:, :, 0]),
        "yesterday": every(versus(_shift(last - o) / sd)),
        "yesterday's last hour": every(versus(_shift(last - cube.close[:, :, 4]) / sd)),
        "five days": every(versus((_shift(last) - _shift(last, 6)) / (sd * np.sqrt(5)))),
        "day so far": rel,
        "peers": rel[peers].mean(axis=1) - rel,
        "same hour": versus(same),
        "breakout": beyond,
        "market": np.broadcast_to(so_far.mean(axis=0), so_far.shape),
    }
    return {k: np.clip(v, -5, 5) for k, v in out.items()}, sd


def conditions(cube: Cube, sd: np.ndarray, score: np.ndarray, mark: int) -> dict[str, np.ndarray]:
    """What is known when a trade opens and might separate good trades from bad ones."""
    move = cube.close[:, :, mark] - cube.open
    spread = lambda x: np.broadcast_to(x, sd.shape)
    return {"size": np.abs(score), "stock_volatility": 1e4 * sd,
            "volume": cube.volume[:, :, : mark + 1].mean(axis=2),
            "market_move": spread(np.abs(move.mean(axis=0) / sd.mean(axis=0))),
            "market_volatility": spread(1e4 * sd.mean(axis=0)),
            "disagreement": spread(move.std(axis=0) / sd.mean(axis=0))}


# ---- trading ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Plan:
    idea: str
    sign: int       # +1: buy the highest scores, -1: buy the lowest
    mark: int       # opens here
    exit: int       # closes here
    share: float    # share of stocks bought and share sold; for "market", the smallest move
    gates: tuple[tuple[str, str, float], ...] = ()

    def text(self) -> str:
        t = f"open {MARKS[self.mark]}, close {MARKS[self.exit]}, "
        if self.idea == "market":
            t += ("follow" if self.sign > 0 else "bet against") + " the market's move so far"
            t += f" if over {self.share:g} normal days" if self.share else ""
        else:
            t += (f"buy the {'highest' if self.sign > 0 else 'lowest'} {self.share:.0%} and short "
                  f"the {'lowest' if self.sign > 0 else 'highest'} {self.share:.0%}")
        return t + "".join(f", only if {c} {op} {v:.3g}" for c, op, v in self.gates)


def settings(idea: str):
    for mark in range(DECIDE):
        for exit_ in sorted({mark + 1, min(mark + 2, M - 1), M - 2, M - 1}):
            if exit_ > mark:
                for share in THRESHOLDS if idea == "market" else SHARES:
                    yield mark, exit_, share


def positions(idea: str, s: np.ndarray, share: float) -> np.ndarray:
    """(S, D) +1 for the highest scores, -1 for the lowest, 0 for no trade."""
    if idea == "market":
        return np.where(np.abs(s) > share, np.sign(s), 0.0) * np.isfinite(s)
    k = max(1, int(round(share * len(s))))
    x = np.where(np.isfinite(s), s, 0.0)
    order = np.partition(x, (k - 1, len(x) - k), axis=0)
    # a score of exactly 0 is "nothing happened" (no breakout), never a trade
    return np.where(x >= order[-k], 1.0, np.where(x <= order[k - 1], -1.0, 0.0)) * (x != 0)


def trades(cube: Cube, plan: Plan, score: np.ndarray, sd: np.ndarray, days=slice(None),
           with_conditions: bool = False) -> dict[str, np.ndarray]:
    """Every position of the plan on the given days; net is in bp after costs. `score` is
    (S, D, DECIDE). For "market" the average stock is one position."""
    s = score[:, :, plan.mark]
    pos = plan.sign * positions(plan.idea, s, plan.share)
    conds = conditions(cube, sd, s, plan.mark) if plan.gates or with_conditions else {}
    for c, op, v in plan.gates:
        pos = pos * (conds[c] > v if op == ">" else conds[c] < v)
    use = np.zeros(pos.shape[1], bool)
    use[days] = True
    pos = pos * use
    move = np.expm1(cube.fill[:, :, plan.exit] - cube.fill[:, :, plan.mark])
    if plan.idea == "market":
        pos, move = pos[:1], move.mean(axis=0, keepdims=True)
    row, day = np.nonzero(pos)
    out = {"row": row, "group": day, "side": pos[row, day],
           "net": 1e4 * pos[row, day] * move[row, day] - COST}
    if with_conditions:
        out["names"] = tuple(conds)
        out["X"] = np.column_stack([conds[c][row, day] for c in conds])
    return out


def by_day(tr: dict, n_days: int) -> np.ndarray:
    """(n_days,) mean profit per position on each day, NaN on days without a trade."""
    n = np.bincount(tr["group"], minlength=n_days)
    with np.errstate(invalid="ignore"):
        return np.bincount(tr["group"], weights=tr["net"], minlength=n_days) / np.where(n, n, np.nan)


# ---- step 2: GBM markets with no edge --------------------------------------------------------
@dataclass(frozen=True)
class MarketModel:
    cube: Cube            # the real one it was fitted to
    vol: np.ndarray       # (S, M) normal size of each hour's move
    a: np.ndarray         # (S,) GARCH reaction
    b: np.ndarray         # (S,) GARCH persistence
    shocks: np.ndarray    # (S, D, M) standardized, each stock and hour averaging zero
    gap: np.ndarray       # (S, D) overnight moves, same
    slip: np.ndarray      # (S, D, M) next traded price against the close, same


def fit_market(cube: Cube) -> MarketModel:
    """Every stock's volatility pattern and shocks, by the same fit as HistoryModel."""
    S, D, _ = cube.close.shape
    path = np.exp(np.concatenate([cube.open[:, :, None], cube.close], axis=2)).reshape(S, -1)
    slots = np.tile(np.arange(M + 1), D)
    shapes = [fit_shape(p, slots, slots == 0, DT, M + 1, 1) for p in path]
    zero = lambda x: x - x.mean(axis=1, keepdims=True)
    y = zero(np.array([s.y for s in shapes]).reshape(S, D, M))
    gap = np.pad(cube.open[:, 1:] - cube.close[:, :-1, -1], ((0, 0), (1, 0)))
    return MarketModel(cube, np.array([s.sigma * np.sqrt(DT) * s.season[1:] for s in shapes]),
                       np.array([s.a for s in shapes]), np.array([s.b for s in shapes]),
                       y / y.std(axis=(1, 2), keepdims=True), zero(gap), zero(cube.fill - cube.close))


def simulate_market(m: MarketModel, days: int, seed) -> Cube:
    """GBM steps for all stocks at once. The shocks of one real hour are drawn for all stocks
    together, so they move together as real stocks do, but the order of the hours is random: no
    score can say anything about a later move. Volume comes along with its hour."""
    rng = np.random.default_rng(seed)
    S, D, _ = m.shocks.shape
    pick, hours = rng.integers(0, D, (days, M)), np.arange(M)
    e, volume = m.shocks[:, pick, hours], m.cube.volume[:, pick, hours]
    gap = m.gap[:, rng.integers(0, D, days)]
    r = np.empty_like(e)
    h = np.ones(S)
    for d in range(days):
        for j in range(M):
            s = m.vol[:, j] * np.sqrt(h)
            r[:, d, j] = s * e[:, d, j] - 0.5 * s * s
            h = np.minimum(1 - m.a - m.b + m.a * h * e[:, d, j] ** 2 + m.b * h, H_MAX)
    day = r.sum(axis=2)
    start = m.cube.open[:, :1] + np.cumsum(gap, axis=1) + np.cumsum(day, axis=1) - day
    close = start[:, :, None] + np.cumsum(r, axis=2)
    return Cube(m.cube.names, tuple(map(str, range(days))), start, close,
                close + m.slip[:, pick, hours], volume)


# ---- step 1: the pattern ----------------------------------------------------------------------
@dataclass(frozen=True)
class Edge:
    """What the scores said about the next hour, for each decision hour."""

    coef: np.ndarray   # (DECIDE, k) shrunk; k scores
    raw: np.ndarray    # before shrinkage
    p_value: float
    shrink: float


def next_moves(cube: Cube, sd: np.ndarray, market: bool) -> np.ndarray:
    """(S, D, DECIDE) move from each mark's fill to the next one's, in normal days."""
    y = np.diff(cube.fill, axis=2)
    if market:
        return np.broadcast_to(y.mean(axis=0) / sd.mean(axis=0)[:, None], y.shape)
    return (y - y.mean(axis=0)) / sd[:, :, None]


def learn(X: list[np.ndarray], y: np.ndarray, days: slice, market: bool = False) -> Edge:
    """QR regression of next moves on scores, one per hour, errors clustered by day. X is a list
    of (S, D, DECIDE) scores."""
    S = 1 if market else len(y)
    D = np.arange(y.shape[1])[days]
    group = np.tile(D, S)
    coef, F_sum, df = np.zeros((DECIDE, len(X))), 0.0, 0
    for m in range(DECIDE):
        A = np.column_stack([x[:S, days, m].ravel() for x in X])
        # At 10:30 no breakout can have happened yet, and the day so far is the first hour.
        use = A.any(axis=0) & ~np.array([any(np.allclose(A[:999, i], A[:999, j]) for i in range(j))
                                         for j in range(A.shape[1])])
        if not use.any():
            continue
        B = np.column_stack([np.ones(len(A)), A[:, use]])
        b, V = cluster_ols(B, y[:S, days, m].ravel(), group)
        F, _ = wald(b[1:], V[1:, 1:], len(D))
        coef[m, use] = b[1:]
        F_sum += F * use.sum()
        df += use.sum()
    F = F_sum / max(df, 1)
    shrink = max(0.0, 1 - 1 / F) if F > 0 else 0.0
    return Edge(shrink * coef, coef, float(stats.chi2.sf(F_sum, df)), shrink)


# ---- step 3: refine on simulated markets --------------------------------------------------------
class Practice:
    """No-edge markets to try settings on. A learned pattern moves every price by a known
    amount, so its effect on a trade is added to the no-edge result instead of simulating
    everything again for each pattern."""

    def __init__(self, model: MarketModel, n: int = 2, days: int = 360, seed: int = 0):
        self.worlds = []
        for i in range(n):
            cube = simulate_market(model, days, (seed, i))
            s, sd = scores(cube)
            self.worlds.append((cube, s, sd))
        self.table = {idea: [self._try(w, idea, w[1][idea]) for w in self.worlds]
                      for idea in SINGLE + ["market"]}

    @staticmethod
    def _try(world, idea: str, score: np.ndarray, push: np.ndarray | None = None) -> dict:
        """Per setting: (spread of the daily profit in bp, days traded, bp of profit that a
        coefficient of 1 at each hour adds; or if push is given, the bp it adds in total)."""
        cube, _, sd = world
        warm = slice(VOL_DAYS + 5, None)
        size = np.broadcast_to(sd.mean(axis=0), sd.shape) if idea == "market" else sd
        push = 1e4 * (score if push is None else push) * size[:, :, None]
        out, pos = {}, {}
        for mark, exit_, share in settings(idea):
            if (mark, share) not in pos:
                p = positions(idea, score[:, :, mark], share)[:, warm]
                p = p[:1] if idea == "market" else p
                n = np.abs(p).sum(axis=0)
                w = p[:, n > 0] / n[n > 0]
                pos[mark, share] = w, n > 0, np.einsum("sd,sdh->h", w, push[:len(w), warm][:, n > 0])
            w, on, add = pos[mark, share]
            if on.sum() < 20:
                continue
            f = cube.fill[:, warm, exit_] - cube.fill[:, warm, mark]
            f = f.mean(axis=0, keepdims=True) if idea == "market" else f
            daily = 1e4 * (w * f[:, on]).sum(axis=0)
            out[mark, exit_, share] = daily.std(), on.sum(), on.size, add / on.sum()
        return out

    def refine(self, idea: str, edge: Edge) -> tuple[Plan, float, float]:
        """(best plan, its simulated profit per position after costs, t over the simulation)."""
        # With no pattern left after shrinking, a sliver of it still says which way to bet.
        coef = edge.coef if edge.shrink > 0 else 0.05 * edge.raw
        if idea == "combined":
            tables = []
            for w in self.worlds:
                f = forecast(w[1], coef)
                tables.append(self._try(w, idea, f, f))
            coef = np.ones((DECIDE, 1))
        else:
            tables = self.table[idea]
        best = None
        for key in set.intersection(*(set(t) for t in tables)):
            mark, exit_, _ = key
            sd, n, total, add = (np.mean([t[key][i] for t in tables], axis=0) for i in range(4))
            gross = float(add[mark:exit_] @ coef[mark:exit_, 0])
            net = abs(gross) - COST
            # Good settings: the steadiest total profit. If none pays, the smallest loss.
            rank = (1, net / sd * np.sqrt(n)) if net > 0 else (0, net)
            if best is None or (rank, key) > best[0]:
                best = (rank, key), Plan(idea, 1 if gross >= 0 else -1, *key), net, \
                    net / sd * np.sqrt(n * len(tables))
        return best[1:]


def forecast(s: dict[str, np.ndarray], coef: np.ndarray) -> np.ndarray:
    return sum(coef[:, k] * s[idea] for k, idea in enumerate(SINGLE))


# ---- step 4: residuals ---------------------------------------------------------------------------
def add_gates(cube, plan: Plan, score, sd, days: slice, max_gates: int = 2) -> tuple[Plan, list]:
    """Filters from the QR regression of past profits on conditions(). Weeks take turns: one half
    suggests a filter, the other must confirm it."""
    log = []
    if plan.idea == "market":
        return plan, log  # one trade a day is too few to split further
    day = np.arange(cube.close.shape[1])[days]
    half = (day // 5) % 2
    for turn in range(max_gates):
        tr = trades(cube, plan, score, sd, day[half == turn % 2], with_conditions=True)
        gate, info = propose_gate(tr, floor=len(tr["net"]) / 4)
        if gate is None:
            break
        new = Plan(**{**plan.__dict__, "gates": plan.gates + (gate,)})
        old_tr, new_tr = (trades(cube, p, score, sd, day[half != turn % 2]) for p in (plan, new))
        y = np.concatenate([old_tr["net"], new_tr["net"]])
        d = np.repeat([0.0, 1.0], [len(old_tr["net"]), len(new_tr["net"])])
        gain_t = 0.0
        if len(np.unique(new_tr["group"])) >= 20:
            b, V = cluster_ols(np.column_stack([np.ones(len(y)), d]), y,
                               np.concatenate([old_tr["group"], new_tr["group"]]))
            gain_t = float(b[1] / np.sqrt(V[1, 1]))
        log.append({"gate": list(gate), "gain_t": gain_t, "kept": gain_t > 1.96})
        if gain_t <= 1.96:
            break
        plan = new
    return plan, log


# ---- all steps, walking forward ---------------------------------------------------------------------
@dataclass(frozen=True)
class Fitted:
    plan: Plan
    edge: Edge
    sim_net: float
    sim_t: float
    log: list


def fit_plan(cube, s, sd, y, idea: str, days: slice, practice: Practice) -> tuple[Fitted, np.ndarray]:
    """Steps 1 to 4 on the given days. Also returns the scores to trade on."""
    if idea == "combined":
        edge = learn([s[i] for i in SINGLE], y[0], days)
        score = forecast(s, edge.coef if edge.shrink > 0 else 0.05 * edge.raw)
    else:
        edge = learn([s[idea]], y[int(idea == "market")], days, idea == "market")
        score = s[idea]
    plan, net, t = practice.refine(idea, edge)
    plan, log = add_gates(cube, plan, score, sd, days)
    return Fitted(plan, edge, net, t, log), score


def walk_forward(cube: Cube, practice: Practice, ideas=tuple(IDEAS)) -> dict[str, dict]:
    """Trade every idea on days its plan was not made on. "switching" trades whichever idea did
    best on the simulated markets at each refit, and nothing if none made money there."""
    s, sd = scores(cube)
    y = [next_moves(cube, sd, market) for market in (False, True)]
    D = cube.close.shape[1]
    parts = {idea: [] for idea in (*ideas, "switching")}
    fits = {idea: [] for idea in parts}
    for start in range(WARM, D, REFIT):
        test = slice(start, min(start + REFIT, D))
        done = {}
        for idea in ideas:
            fit, score = fit_plan(cube, s, sd, y, idea, slice(VOL_DAYS + 1, start), practice)
            tr = trades(cube, fit.plan, score, sd, test)
            parts[idea].append(tr)
            fits[idea].append(fit)
            done[idea] = fit, tr
        idea = max(ideas, key=lambda i: done[i][0].sim_t if done[i][0].edge.shrink > 0 else -np.inf)
        fit, tr = done[idea]
        if fit.edge.shrink > 0 and fit.sim_net > 0:
            parts["switching"].append(tr)
            fits["switching"].append(fit)
    out = {}
    for idea, p in parts.items():
        tr = {k: np.concatenate([x[k] for x in p]) if p else np.zeros(0, int if k != "net" else float)
              for k in ("row", "group", "side", "net")}
        daily = by_day(tr, D)
        ok = np.isfinite(daily)
        out[idea] = {"trades": tr, "daily": daily, "fits": fits[idea],
                     "grade": grade_trades(daily[ok], np.flatnonzero(ok))}
    return out


def luck(model: MarketModel, practice: Practice, seed: int) -> dict[str, float]:
    """t of every idea in one simulated market without any edge, everything else the same."""
    D = model.cube.close.shape[1]
    res = walk_forward(simulate_market(model, D, (1000, seed)), practice)
    return {i: r["grade"].t if r["grade"].clusters >= 20 else 0.0 for i, r in res.items()}


def days_needed(g: Grade, edge: float) -> int:
    """Days of trading needed to notice a true profit of `edge` bp per position."""
    z = stats.norm.ppf(1 - ALPHA) + stats.norm.ppf(POWER)
    return int(np.ceil((z * g.sd / edge) ** 2))
