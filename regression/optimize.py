"""Choose decision inputs ("levers") to maximize predicted profit, with uncertainty.

    profit(x) = y_hat(x) - sum_j cost_j * x_j

y_hat comes from a fitted OLS model, so the levers enter through whatever features the
model uses: sqrt(ad_spend), center(ad_spend)^2, ad_spend*promo, ...

Design choices:
  * Grid search over each lever's observed range. Transparent, no local optima, and it
    never extrapolates. If the best point sits on the edge of the range, it is flagged:
    the true optimum may lie outside the data, where the model says nothing reliable.
  * Uncertainty: draw beta ~ N(beta_hat, Cov(beta_hat)) and re-optimize for each draw.
    This captures estimation noise in beta only. It does not account for a misspecified
    model (wrong curve shape) or confounding, so it can't show the levers are causal.
    (A multivariate t would be slightly wider for small n; for n >> p the two agree.)
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .design import design_matrix
from .features import Features
from .ols import OLSResult, _freeze

_GRID_BUDGET = 20_000  # total grid points across all levers
_CHUNK = 250           # beta draws evaluated at once (bounds memory at grid * chunk)


@dataclass(frozen=True)
class OptimizationResult:
    levers: tuple[str, ...]
    costs: np.ndarray            # (k,) cost per unit of each lever
    fixed: Mapping[str, float]   # values held fixed for the non-lever inputs
    lo: np.ndarray               # (k,) observed min of each lever
    hi: np.ndarray               # (k,) observed max

    # optimum under beta_hat
    x_opt: np.ndarray            # (k,)
    revenue_opt: float
    profit_opt: float
    revenue_pi: np.ndarray       # (2,) prediction interval for one new period at x_opt
    at_edge: np.ndarray          # (k,) bool: optimum on the boundary of the data range

    # status quo = average past decision
    x_base: np.ndarray
    profit_base: float

    # simulation over beta draws
    x_draws: np.ndarray          # (d, k) optimal levers per draw
    profit_draws: np.ndarray     # (d,) optimal profit per draw
    p_beats_base: float          # share of draws where x_opt earns more than x_base
    edge_share: float            # share of draws whose optimum is on the edge

    # full response surface under beta_hat, for plotting
    grid: np.ndarray             # (m, k)
    profit_curve: np.ndarray     # (m,)
    alpha: float

    def __post_init__(self):
        _freeze(self)

    def summary(self) -> str:
        lvl = f"{100 * (1 - self.alpha):g}%"
        qs = [100 * self.alpha / 2, 100 * (1 - self.alpha / 2)]
        x_lo, x_hi = np.percentile(self.x_draws, qs, axis=0)
        p_lo, p_hi = np.percentile(self.profit_draws, qs)
        w = max(len(s) for s in self.levers)

        lines = ["profit = predicted revenue - " + " - ".join(
            f"{c:g}*{n}" for n, c in zip(self.levers, self.costs))]
        if self.fixed:
            lines.append("held fixed: " + ", ".join(f"{k}={v:g}" for k, v in self.fixed.items()))
        lines.append("")
        lines.append(f"{'lever':<{w}}  {'optimal':>9}  {lvl + ' range (draws)':>22}  "
                     f"{'data range':>17}  {'avg past':>9}")
        for j, n in enumerate(self.levers):
            flag = "  <- at edge of data" if self.at_edge[j] else ""
            lines.append(
                f"{n:<{w}}  {self.x_opt[j]:>9.4g}  [{x_lo[j]:>9.4g}, {x_hi[j]:>9.4g}]  "
                f"[{self.lo[j]:>7.4g}, {self.hi[j]:>7.4g}]  {self.x_base[j]:>9.4g}{flag}"
            )
        lines += [
            "",
            f"predicted revenue at optimum: {self.revenue_opt:.4g}   "
            f"({lvl} PI for one period: [{self.revenue_pi[0]:.4g}, {self.revenue_pi[1]:.4g}])",
            f"expected profit at optimum:   {self.profit_opt:.4g}   "
            f"({lvl} over draws: [{p_lo:.4g}, {p_hi:.4g}])",
            f"vs. average past decision:    {self.profit_opt - self.profit_base:+.4g}   "
            f"(beats it in {100 * self.p_beats_base:.1f}% of {len(self.profit_draws)} draws)",
        ]
        if self.at_edge.any() or self.edge_share > 0.05:
            lines += [
                "",
                f"[!] Optimum is on the edge of the data in {100 * self.edge_share:.0f}% of draws.",
                "    The model keeps rewarding more of this lever all the way to the end of the data,",
                "    so the real optimum may lie outside it. Collect data there, or use a",
                "    diminishing-returns feature (sqrt, log, center(x)^2).",
            ]
        return "\n".join(lines)


def _grid(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    k = len(lo)
    m = max(2, int(_GRID_BUDGET ** (1.0 / k)))
    axes = [np.linspace(a, b, m) for a, b in zip(lo, hi)]
    return np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)


def optimize_levers(
    res: OLSResult,
    features: Features,
    raw: Mapping[str, np.ndarray],
    levers: Mapping[str, float],
    fixed: Mapping[str, float] | None = None,
    intercept: bool = True,
    n_draws: int = 2000,
    alpha: float = 0.05,
    seed: int | None = 0,
) -> OptimizationResult:
    """Maximize y_hat(x) - cost . x over the observed range of each lever.

    res       fitted model, built from `features` (plus an intercept if `intercept`)
    raw       training data's raw columns, which give the lever ranges and default fixed values
    levers    {column: cost per unit}, the inputs we get to choose
    fixed     {column: value} for the other inputs; any not given use their training mean
    """
    names = tuple(levers)
    if not names:
        raise ValueError("need at least one lever to optimize")
    unknown = [n for n in names if n not in features.columns]
    if unknown:
        raise KeyError(f"lever(s) {unknown} not used by the model; inputs are {features.columns}")
    fixed = dict(fixed or {})
    clash = set(fixed) & set(names)
    if clash:
        raise ValueError(f"{sorted(clash)} cannot be both a lever and fixed")
    extra = [c for c in fixed if c not in features.columns]
    if extra:
        raise KeyError(f"fixed column(s) {extra} not used by the model")
    for c in features.columns:
        if c not in names and c not in fixed:
            fixed[c] = float(np.mean(raw[c]))

    costs = np.array([float(levers[n]) for n in names])
    lo = np.array([float(np.min(raw[n])) for n in names])
    hi = np.array([float(np.max(raw[n])) for n in names])
    if np.any(hi <= lo):
        raise ValueError("a lever is constant in the data; there is no range to search")

    def design(X_levers: np.ndarray) -> np.ndarray:
        m = X_levers.shape[0]
        data = {n: X_levers[:, j] for j, n in enumerate(names)}
        data.update({c: np.full(m, v) for c, v in fixed.items()})
        return design_matrix(features.transform(data), intercept=intercept)[0]

    grid = _grid(lo, hi)
    A_grid = design(grid)
    if A_grid.shape[1] != res.p:
        raise ValueError(f"features build {A_grid.shape[1]} columns but model has {res.p}")
    spend = grid @ costs                                    # (m,)
    tol = 1e-9 * (hi - lo)

    # ---- optimum under beta_hat ---------------------------------------------
    profit_curve = A_grid @ res.beta - spend
    i = int(np.argmax(profit_curve))
    x_opt = grid[i]
    pred = res.predict(A_grid[i], alpha=alpha)
    at_edge = (x_opt <= lo + tol) | (x_opt >= hi - tol)

    x_base = np.array([float(np.mean(raw[n])) for n in names])
    A_base = design(x_base[None, :])[0]
    profit_base = float(A_base @ res.beta - x_base @ costs)

    # ---- simulate beta draws ------------------------------------------------
    rng = np.random.default_rng(seed)
    B = rng.multivariate_normal(res.beta, res.cov_params, size=n_draws, method="cholesky")
    idx = np.empty(n_draws, dtype=int)
    best = np.empty(n_draws)
    for s in range(0, n_draws, _CHUNK):
        P = A_grid @ B[s : s + _CHUNK].T - spend[:, None]  # (m, chunk)
        idx[s : s + _CHUNK] = np.argmax(P, axis=0)
        best[s : s + _CHUNK] = P[idx[s : s + _CHUNK], np.arange(P.shape[1])]
    x_draws = grid[idx]
    edge = np.any((x_draws <= lo + tol) | (x_draws >= hi - tol), axis=1)

    # does the beta_hat recommendation beat the status quo under each plausible beta?
    gain = B @ (A_grid[i] - A_base) - (x_opt - x_base) @ costs

    return OptimizationResult(
        levers=names, costs=costs, fixed=MappingProxyType(fixed), lo=lo, hi=hi,
        x_opt=x_opt, revenue_opt=float(pred.mean[0]), profit_opt=float(profit_curve[i]),
        revenue_pi=pred.pi[0], at_edge=at_edge,
        x_base=x_base, profit_base=profit_base,
        x_draws=x_draws, profit_draws=best, p_beats_base=float(np.mean(gain > 0)),
        edge_share=float(np.mean(edge)),
        grid=grid, profit_curve=profit_curve, alpha=alpha,
    )
