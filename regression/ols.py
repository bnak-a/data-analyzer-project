"""Ordinary least squares via QR, with classical (Gaussian-error) inference.

Model:  y = A beta + eps,   eps ~ N(0, sigma^2 I)

Fit:    A = QR (reduced)  =>  min ||A beta - y||^2  is solved by  R beta = Q^T y.
        QR avoids forming A^T A, whose condition number is cond(A)^2.

Inference uses (A^T A)^{-1} = (R^T R)^{-1} = R^{-1} R^{-T}, so we never invert A^T A.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from functools import cached_property

import numpy as np
from scipy import stats
from scipy.linalg import solve_triangular


def _freeze(obj) -> None:
    """Copy every ndarray field of a frozen dataclass and mark it read-only."""
    for f in fields(obj):
        val = getattr(obj, f.name)
        if isinstance(val, np.ndarray):
            val = val.copy()
            val.setflags(write=False)
            object.__setattr__(obj, f.name, val)


@dataclass(frozen=True)
class Prediction:
    """Point predictions at new inputs, with a CI for the mean and a prediction interval."""

    mean: np.ndarray      # A_new @ beta
    se_mean: np.ndarray   # sqrt(sigma^2 a^T (A^T A)^{-1} a)
    se_obs: np.ndarray    # sqrt(se_mean^2 + sigma^2): adds the new observation's own noise
    ci: np.ndarray        # (m, 2) interval for E[y | a]
    pi: np.ndarray        # (m, 2) interval for a new y at a
    alpha: float

    def __post_init__(self):
        _freeze(self)


@dataclass(frozen=True)
class OLSResult:
    """Everything needed to reproduce a fit. Derived statistics are lazy and cached.

    Stored:  A (n, p), y (n,), Q (n, p), R (p, p), beta (p,), names (p,)
    """

    A: np.ndarray
    y: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    beta: np.ndarray
    names: tuple[str, ...]

    def __post_init__(self):
        _freeze(self)

    # ---- dimensions ---------------------------------------------------------
    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def p(self) -> int:
        return self.A.shape[1]

    @property
    def df_resid(self) -> int:
        return self.n - self.p

    @cached_property
    def has_const(self) -> bool:
        """True if some column of A is constant and nonzero (an intercept)."""
        return bool(np.any((np.ptp(self.A, axis=0) == 0) & (self.A[0] != 0)))

    @property
    def df_model(self) -> int:
        return self.p - int(self.has_const)

    # ---- fit ----------------------------------------------------------------
    @cached_property
    def fitted(self) -> np.ndarray:
        return self.A @ self.beta

    @cached_property
    def resid(self) -> np.ndarray:
        return self.y - self.fitted

    @cached_property
    def rss(self) -> float:
        return float(self.resid @ self.resid)

    @cached_property
    def tss(self) -> float:
        """Total sum of squares: centered with an intercept, uncentered without."""
        yc = self.y - self.y.mean() if self.has_const else self.y
        return float(yc @ yc)

    @cached_property
    def sigma2(self) -> float:
        """Unbiased error variance: RSS / (n - p)."""
        return self.rss / self.df_resid

    @cached_property
    def rsquared(self) -> float:
        return 1.0 - self.rss / self.tss

    @cached_property
    def rsquared_adj(self) -> float:
        return 1.0 - (1.0 - self.rsquared) * (self.n - int(self.has_const)) / self.df_resid

    # ---- coefficient inference ---------------------------------------------
    @cached_property
    def R_inv(self) -> np.ndarray:
        return solve_triangular(self.R, np.eye(self.p), lower=False)

    @cached_property
    def cov_params(self) -> np.ndarray:
        """Var(beta_hat) = sigma^2 (A^T A)^{-1} = sigma^2 R^{-1} R^{-T}."""
        return self.sigma2 * (self.R_inv @ self.R_inv.T)

    @cached_property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov_params))

    @cached_property
    def tvalues(self) -> np.ndarray:
        """t_j = beta_j / se_j, which is t(n - p) under H0: beta_j = 0."""
        return self.beta / self.se

    @cached_property
    def pvalues(self) -> np.ndarray:
        return 2.0 * stats.t.sf(np.abs(self.tvalues), self.df_resid)

    def conf_int(self, alpha: float = 0.05) -> np.ndarray:
        """(p, 2) array of beta_j -/+ t_{1-alpha/2, n-p} * se_j."""
        q = stats.t.ppf(1.0 - alpha / 2.0, self.df_resid)
        return np.column_stack([self.beta - q * self.se, self.beta + q * self.se])

    @cached_property
    def fvalue(self) -> float:
        """Overall F-test of H0: all non-intercept betas = 0."""
        return ((self.tss - self.rss) / self.df_model) / self.sigma2

    @cached_property
    def f_pvalue(self) -> float:
        return float(stats.f.sf(self.fvalue, self.df_model, self.df_resid))

    # ---- prediction ---------------------------------------------------------
    def predict(self, A_new, alpha: float = 0.05) -> Prediction:
        """Predict at new design rows A_new (m, p) or (p,).

        a^T (A^T A)^{-1} a = ||R^{-T} a||^2, computed with one triangular solve.
        """
        A_new = np.atleast_2d(np.asarray(A_new, dtype=float))
        if A_new.shape[1] != self.p:
            raise ValueError(f"A_new has {A_new.shape[1]} columns, model has {self.p}")

        mean = A_new @ self.beta
        z = solve_triangular(self.R, A_new.T, trans="T", lower=False)  # R^T z = a
        se_mean = np.sqrt(self.sigma2 * np.sum(z**2, axis=0))
        se_obs = np.sqrt(se_mean**2 + self.sigma2)

        q = stats.t.ppf(1.0 - alpha / 2.0, self.df_resid)
        return Prediction(
            mean=mean,
            se_mean=se_mean,
            se_obs=se_obs,
            ci=np.column_stack([mean - q * se_mean, mean + q * se_mean]),
            pi=np.column_stack([mean - q * se_obs, mean + q * se_obs]),
            alpha=alpha,
        )

    # ---- display ------------------------------------------------------------
    def summary(self, alpha: float = 0.05) -> str:
        ci = self.conf_int(alpha)
        lvl = f"{100 * (1 - alpha):g}%"
        w = max(8, *(len(s) for s in self.names))
        head = (
            f"OLS   n = {self.n}   p = {self.p}   df_resid = {self.df_resid}\n"
            f"R^2 = {self.rsquared:.4f}   adj R^2 = {self.rsquared_adj:.4f}   "
            f"sigma = {np.sqrt(self.sigma2):.4g}\n"
            f"F({self.df_model}, {self.df_resid}) = {self.fvalue:.4g}   "
            f"p = {self.f_pvalue:.3g}\n"
        )
        cols = f"{'':<{w}} {'coef':>11} {'std err':>11} {'t':>8} {'P>|t|':>8}  {lvl + ' CI':>25}"
        rows = [
            f"{nm:<{w}} {b:>11.4f} {s:>11.4f} {t:>8.3f} {pv:>8.3g}  "
            f"[{lo:>10.4f}, {hi:>10.4f}]"
            for nm, b, s, t, pv, (lo, hi) in zip(
                self.names, self.beta, self.se, self.tvalues, self.pvalues, ci
            )
        ]
        rule = "-" * len(cols)
        return "\n".join([head + rule, cols, rule, *rows, rule])


def fit_ols(A, y, names: Sequence[str] | None = None) -> OLSResult:
    """Fit y ~ A by least squares using reduced QR and back substitution."""
    A = np.asarray(A, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got shape {A.shape}")
    n, p = A.shape
    if y.shape[0] != n:
        raise ValueError(f"A has {n} rows but y has {y.shape[0]}")
    if n <= p:
        raise ValueError(f"need n > p for inference, got n={n}, p={p}")
    if not (np.isfinite(A).all() and np.isfinite(y).all()):
        raise ValueError("A and y must be finite (drop or impute NaNs first)")

    names = tuple(names) if names is not None else tuple(f"b{j}" for j in range(p))
    if len(names) != p:
        raise ValueError(f"got {len(names)} names for {p} columns")

    Q, R = np.linalg.qr(A, mode="reduced")  # Q: (n, p) orthonormal cols, R: (p, p) upper

    # A rank-deficient A shows up as a ~0 on R's diagonal; R beta = Q^T y then has no unique solution.
    d = np.abs(np.diag(R))
    tol = max(n, p) * np.finfo(float).eps * d.max()
    bad = [names[j] for j in np.flatnonzero(d <= tol)]
    if bad:
        raise np.linalg.LinAlgError(f"design matrix is rank deficient; collinear column(s): {bad}")

    beta = solve_triangular(R, Q.T @ y, lower=False)
    return OLSResult(A=A, y=y, Q=Q, R=R, beta=beta, names=names)
