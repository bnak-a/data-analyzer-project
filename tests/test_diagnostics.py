import numpy as np
import pytest
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan

from regression import breusch_pagan, condition_number, design_matrix, fit_ols, simulate_linear

RTOL = 1e-8


def _fit(A, y):
    return fit_ols(A, y), sm.OLS(y, A).fit()


def _heteroskedastic(n=300, seed=0):
    """Noise sd grows with x, as in revenue noise that scales with ad spend."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, n)
    A, _ = design_matrix(x)
    y = 50 + 3.2 * x + rng.normal(0, 0.5 + 0.3 * x)
    return A, y


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_breusch_pagan_matches_statsmodels(seed):
    _, A, y = simulate_linear([5.0, 1.5, -0.7, 2.0], n=150, seed=seed)
    ours, ref = _fit(A, y)
    lm, lm_p, f, f_p = het_breuschpagan(ref.resid, A)  # robust=True (Koenker) by default
    bp = breusch_pagan(ours)
    np.testing.assert_allclose([bp.lm, bp.fvalue], [lm, f], rtol=RTOL)
    np.testing.assert_allclose([bp.lm_pvalue, bp.f_pvalue], [lm_p, f_p], rtol=1e-6)
    assert bp.df == 3


def test_breusch_pagan_detects_heteroskedasticity():
    bp = breusch_pagan(fit_ols(*_heteroskedastic()))
    assert bp.lm_pvalue < 1e-6


def test_breusch_pagan_size_under_null():
    """With constant variance, a 5% test should reject about 5% of the time."""
    rejections = [
        breusch_pagan(fit_ols(*simulate_linear([1.0, 2.0, -1.0], n=100, seed=s)[1:])).lm_pvalue < 0.05
        for s in range(400)
    ]
    assert 0.02 < np.mean(rejections) < 0.09


def test_breusch_pagan_requires_intercept():
    _, A, y = simulate_linear([0.0, 2.0], seed=0)
    with pytest.raises(ValueError):
        breusch_pagan(fit_ols(A[:, 1:], y))


def test_condition_number_matches_statsmodels():
    _, A, y = simulate_linear([5.0, 1.5, -0.7], n=100, seed=0)
    ours, ref = _fit(A, y)
    np.testing.assert_allclose(condition_number(ours), ref.condition_number, rtol=1e-8)
    np.testing.assert_allclose(condition_number(ours), np.linalg.cond(A), rtol=1e-8)


def test_scaled_condition_number():
    _, A, y = simulate_linear([5.0, 1.5], n=100, seed=0)
    res = fit_ols(A, y)
    expected = np.linalg.cond(A / np.linalg.norm(A, axis=0))
    np.testing.assert_allclose(condition_number(res, scale=True), expected, rtol=1e-8)


def test_scaled_condition_number_ignores_units():
    _, A, y = simulate_linear([5.0, 1.5], n=100, seed=0)
    A_cents = A * [1.0, 100.0]  # same data, inputs in cents instead of dollars
    raw = condition_number(fit_ols(A, y)), condition_number(fit_ols(A_cents, y))
    scaled = condition_number(fit_ols(A, y), True), condition_number(fit_ols(A_cents, y), True)
    assert not np.isclose(*raw)
    np.testing.assert_allclose(*scaled, rtol=1e-10)


def test_condition_number_flags_near_collinearity():
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=200)
    x2 = x1 + rng.normal(scale=1e-3, size=200)  # nearly a copy of x1
    A, _ = design_matrix(np.column_stack([x1, x2]))
    res = fit_ols(A, x1 + x2 + rng.normal(size=200))
    assert condition_number(res, scale=True) > 30
