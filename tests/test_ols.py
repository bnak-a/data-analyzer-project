"""Phase 1 gate: every OLS quantity matches statsmodels (and lstsq) to numerical tolerance."""

import numpy as np
import pytest
import statsmodels.api as sm

from regression import design_matrix, fit_ols, load_csv, simulate_linear

RTOL = 1e-8


def _cases():
    # simple regression, the ad-spend shape
    _, A, y = simulate_linear([50.0, 3.2], n=200, seed=0)
    yield "simple", A, y
    # multiple regression
    _, A, y = simulate_linear([5.0, 1.5, -0.7, 0.0, 2.0], n=150, sigma=4.0, seed=1)
    yield "multiple", A, y
    # small n: t quantiles differ visibly from normal ones
    _, A, y = simulate_linear([1.0, 0.5], n=8, sigma=2.0, seed=2)
    yield "small_n", A, y
    # feature transforms are just extra columns of A
    rng = np.random.default_rng(3)
    x = rng.uniform(1, 10, 120)
    A, _ = design_matrix(np.column_stack([x, x**2, np.log(x), np.sin(x)]))
    y = A @ [2.0, 1.0, -0.1, 3.0, 0.5] + rng.normal(0, 1, 120)
    yield "transforms", A, y
    # no intercept: R^2 and F use the uncentered TSS
    _, A, y = simulate_linear([0.0, 2.0, -1.0], n=60, seed=4)
    yield "no_const", A[:, 1:], y


CASES = list(_cases())
IDS = [c[0] for c in CASES]


@pytest.fixture(params=CASES, ids=IDS)
def pair(request):
    _, A, y = request.param
    return fit_ols(A, y), sm.OLS(y, A).fit(), A, y


def test_beta_matches_lstsq(pair):
    ours, _, A, y = pair
    ref, *_ = np.linalg.lstsq(A, y, rcond=None)
    np.testing.assert_allclose(ours.beta, ref, rtol=RTOL)


def test_coefficient_inference(pair):
    ours, ref, *_ = pair
    np.testing.assert_allclose(ours.beta, ref.params, rtol=RTOL)
    np.testing.assert_allclose(ours.se, ref.bse, rtol=RTOL)
    np.testing.assert_allclose(ours.tvalues, ref.tvalues, rtol=RTOL)
    np.testing.assert_allclose(ours.pvalues, ref.pvalues, rtol=1e-6, atol=1e-300)
    np.testing.assert_allclose(ours.cov_params, ref.cov_params(), rtol=RTOL)
    for alpha in (0.05, 0.01, 0.2):
        np.testing.assert_allclose(ours.conf_int(alpha), ref.conf_int(alpha), rtol=RTOL)


def test_fit_statistics(pair):
    ours, ref, *_ = pair
    assert ours.df_resid == ref.df_resid
    assert ours.df_model == ref.df_model
    np.testing.assert_allclose(ours.resid, ref.resid, rtol=RTOL, atol=1e-9)
    np.testing.assert_allclose(ours.rss, ref.ssr, rtol=RTOL)
    np.testing.assert_allclose(ours.sigma2, ref.scale, rtol=RTOL)
    np.testing.assert_allclose(ours.rsquared, ref.rsquared, rtol=RTOL)
    np.testing.assert_allclose(ours.rsquared_adj, ref.rsquared_adj, rtol=RTOL)
    np.testing.assert_allclose(ours.fvalue, ref.fvalue, rtol=RTOL)
    np.testing.assert_allclose(ours.f_pvalue, ref.f_pvalue, rtol=1e-6, atol=1e-300)


@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_prediction_intervals(pair, alpha):
    ours, ref, A, _ = pair
    # include rows well outside the data to exercise extrapolation
    A_new = np.vstack([A[:5], A[:3] * 3.0])
    pred = ours.predict(A_new, alpha=alpha)
    sf = ref.get_prediction(A_new).summary_frame(alpha=alpha)
    np.testing.assert_allclose(pred.mean, sf["mean"], rtol=RTOL)
    np.testing.assert_allclose(pred.se_mean, sf["mean_se"], rtol=RTOL)
    np.testing.assert_allclose(pred.ci, sf[["mean_ci_lower", "mean_ci_upper"]], rtol=RTOL)
    np.testing.assert_allclose(pred.pi, sf[["obs_ci_lower", "obs_ci_upper"]], rtol=RTOL)


def test_prediction_interval_widens_when_extrapolating():
    X, A, y = simulate_linear([50.0, 3.2], n=200, x_range=(0, 100), seed=0)
    res = fit_ols(A, y)
    A_new, _ = design_matrix(np.array([50.0, 100.0, 200.0, 400.0]))
    width = np.diff(res.predict(A_new).pi, axis=1).ravel()
    assert np.all(np.diff(width) > 0)


def test_single_row_predict():
    _, A, y = simulate_linear([50.0, 3.2], seed=0)
    res = fit_ols(A, y)
    assert res.predict([1.0, 10.0]).mean.shape == (1,)


def test_rank_deficient_raises():
    _, A, y = simulate_linear([1.0, 2.0, 3.0], n=50, seed=5)
    A_bad = np.column_stack([A, 2 * A[:, 1] - A[:, 2]])
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        fit_ols(A_bad, y)


def test_result_is_immutable():
    _, A, y = simulate_linear([1.0, 2.0], seed=0)
    res = fit_ols(A, y)
    with pytest.raises(ValueError):
        res.beta[0] = 0.0
    with pytest.raises(AttributeError):
        res.beta = np.zeros(2)
    A[0, 1] = 1e6  # mutating the caller's array must not change the result
    assert res.A[0, 1] != 1e6


def test_load_csv(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("ads,price,revenue,store\n1,10,5,a\n2,,7,b\n3,12,9,c\n4,13,11,d\n")
    ds = load_csv(path, y="revenue", x=["ads", "price"])
    assert ds.X.shape == (3, 2)
    assert ds.n_dropped == 1
    assert ds.x_names == ("ads", "price")
    with pytest.raises(KeyError):
        load_csv(path, y="revenue", x=["nope"])
    with pytest.raises(TypeError):
        load_csv(path, y="revenue", x=["store"])
