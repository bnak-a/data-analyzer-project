"""Assumption checks. Each takes a fitted OLSResult and returns a number or a small frozen result."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .ols import OLSResult, fit_ols


@dataclass(frozen=True)
class BreuschPaganResult:
    """Test of H0: Var(eps_i) = sigma^2 for all i (homoskedastic errors)."""

    lm: float          # n * R^2 of the auxiliary regression
    lm_pvalue: float   # from chi^2(df)
    df: int            # number of non-constant regressors
    fvalue: float      # F-form of the same auxiliary regression
    f_pvalue: float

    def __str__(self) -> str:
        return (
            f"Breusch-Pagan: LM = {self.lm:.4g} (chi2 df={self.df}, p = {self.lm_pvalue:.3g}),  "
            f"F = {self.fvalue:.4g} (p = {self.f_pvalue:.3g})"
        )


def breusch_pagan(res: OLSResult) -> BreuschPaganResult:
    """Koenker's studentized Breusch-Pagan test.

    Regress the squared residuals e_i^2 on the same design A. If the variance does not
    depend on the inputs, A has no power to explain e^2, so the auxiliary R^2 is ~0.
    Under H0, LM = n * R^2_aux ~ chi^2(p - 1).

    Koenker's version (n R^2) stays valid when the errors are not normal. The original
    BP statistic (ESS / 2 on e^2 / sigma^2) assumes normal errors.
    """
    if not res.has_const:
        raise ValueError("Breusch-Pagan needs a model with an intercept")

    aux = fit_ols(res.A, res.resid**2, res.names)
    lm = res.n * aux.rsquared
    df = aux.df_model
    return BreuschPaganResult(
        lm=lm,
        lm_pvalue=float(stats.chi2.sf(lm, df)),
        df=df,
        fvalue=aux.fvalue,
        f_pvalue=aux.f_pvalue,
    )


def condition_number(res: OLSResult, scale: bool = False) -> float:
    """2-norm condition number of the design matrix, sigma_max / sigma_min.

    A = QR with Q orthonormal, so A and R have the same singular values: cond(A) = cond(R).
    That reduces an (n, p) problem to a (p, p) one.

    Raw cond depends on units (ad spend in dollars vs. thousands changes it). With
    scale=True each column of A is scaled to unit length first (Belsley-Kuh-Welsch). Then
    cond measures collinearity alone; values above ~30 suggest a problem.
    Scaling A's columns by D scales R's columns by D too, so R is still enough.
    """
    R = res.R
    if scale:
        R = R / np.linalg.norm(res.A, axis=0)  # ||A_j|| = ||R_j|| since Q preserves norms
    return float(np.linalg.cond(R))
