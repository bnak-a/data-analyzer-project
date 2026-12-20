import numpy as np
import pytest

from regression import Features, design_matrix, fit_ols, optimize_levers

rng = np.random.default_rng(0)
N = 400


def _setup(exprs, raw, y):
    f = Features.fit(exprs, raw)
    A, names = design_matrix(f.transform(raw), f.names)
    return fit_ols(A, y, names), f


def _sales(curve="sqrt", sigma=6.0, seed=1):
    r = np.random.default_rng(seed)
    raw = {"ad": r.uniform(5, 60, N), "price": r.uniform(18, 25, N),
           "promo": r.binomial(1, 0.3, N).astype(float)}
    resp = 12 * np.sqrt(raw["ad"]) if curve == "sqrt" else 4.0 * raw["ad"]
    y = 100 + resp - 3 * raw["price"] + 25 * raw["promo"] + r.normal(0, sigma, N)
    return raw, y


def test_quadratic_optimum_matches_calculus():
    raw = {"ad": rng.uniform(0, 50, N)}
    y = 10 + 3 * raw["ad"] - 0.04 * raw["ad"] ** 2 + rng.normal(0, 0.5, N)
    res, f = _setup(["ad", "ad^2"], raw, y)
    opt = optimize_levers(res, f, raw, levers={"ad": 1.0}, n_draws=200)
    b0, b1, b2 = res.beta
    analytic = (1.0 - b1) / (2 * b2)  # d/dx [b0 + b1 x + b2 x^2 - x] = 0
    step = (raw["ad"].max() - raw["ad"].min()) / (len(opt.grid) - 1)
    assert abs(opt.x_opt[0] - analytic) <= step
    assert not opt.at_edge[0]


def test_recovers_true_optimum_in_sqrt_world():
    raw, y = _sales("sqrt")
    res, f = _setup(["sqrt(ad)", "price", "promo"], raw, y)
    opt = optimize_levers(res, f, raw, levers={"ad": 1.0}, n_draws=1000)
    lo, hi = np.percentile(opt.x_draws[:, 0], [2.5, 97.5])
    assert lo < 36 < hi  # true optimum: 6/sqrt(a) = 1  =>  a = 36
    assert abs(opt.x_opt[0] - 36) < 6


def test_linear_model_flags_edge():
    raw, y = _sales("linear")
    res, f = _setup(["ad", "price", "promo"], raw, y)
    opt = optimize_levers(res, f, raw, levers={"ad": 1.0}, n_draws=200)
    assert opt.at_edge[0] and opt.x_opt[0] == pytest.approx(raw["ad"].max())
    assert opt.edge_share == 1.0
    assert "edge of the data" in opt.summary()


def test_fixed_inputs_default_to_mean_and_shift_revenue_only():
    raw, y = _sales("sqrt")
    res, f = _setup(["sqrt(ad)", "price", "promo"], raw, y)
    a = optimize_levers(res, f, raw, levers={"ad": 1.0}, n_draws=50)
    b = optimize_levers(res, f, raw, levers={"ad": 1.0}, fixed={"promo": 1.0}, n_draws=50)
    assert a.fixed["promo"] == pytest.approx(raw["promo"].mean())
    assert a.x_opt[0] == b.x_opt[0]  # no interaction: promo cannot move the optimal ad spend
    assert b.revenue_opt > a.revenue_opt


def test_interaction_moves_the_optimum():
    raw, _ = _sales("sqrt")
    y = 100 + (8 + 8 * raw["promo"]) * np.sqrt(raw["ad"]) + rng.normal(0, 3, N)
    res, f = _setup(["sqrt(ad)", "sqrt(ad)*promo", "promo"], raw, y)
    off = optimize_levers(res, f, raw, levers={"ad": 1.0}, fixed={"promo": 0}, n_draws=50)
    on = optimize_levers(res, f, raw, levers={"ad": 1.0}, fixed={"promo": 1}, n_draws=50)
    # profit = c*sqrt(a) - a peaks at a = (c/2)^2: no promo c=8 -> 16; promo c=16 -> 64 (> data max 60)
    assert off.x_opt[0] == pytest.approx(16, abs=3)
    assert on.x_opt[0] > 50 and on.at_edge[0]


def test_two_levers():
    raw, _ = _sales("sqrt")
    raw["radio"] = rng.uniform(0, 40, N)
    y = 100 + 12 * np.sqrt(raw["ad"]) + 8 * np.sqrt(raw["radio"]) + rng.normal(0, 2, N)
    res, f = _setup(["sqrt(ad)", "sqrt(radio)"], raw, y)
    opt = optimize_levers(res, f, raw, levers={"ad": 1.0, "radio": 1.0}, n_draws=200)
    np.testing.assert_allclose(opt.x_opt, [36, 16], atol=4)
    assert opt.grid.shape[1] == 2


def test_beats_baseline_when_baseline_is_bad():
    raw, y = _sales("sqrt", sigma=2.0)
    res, f = _setup(["sqrt(ad)", "price", "promo"], raw, y)
    opt = optimize_levers(res, f, raw, levers={"ad": 3.0}, n_draws=500)  # costly ads: a* = 4 -> edge 5
    assert opt.p_beats_base > 0.95


def test_reproducible_with_seed():
    raw, y = _sales("sqrt")
    res, f = _setup(["sqrt(ad)", "price", "promo"], raw, y)
    a = optimize_levers(res, f, raw, levers={"ad": 1.0}, n_draws=100, seed=3)
    b = optimize_levers(res, f, raw, levers={"ad": 1.0}, n_draws=100, seed=3)
    np.testing.assert_array_equal(a.x_draws, b.x_draws)


@pytest.mark.parametrize(
    "kwargs, err",
    [
        ({"levers": {}}, ValueError),
        ({"levers": {"tv": 1.0}}, KeyError),
        ({"levers": {"ad": 1.0}, "fixed": {"ad": 3.0}}, ValueError),
        ({"levers": {"ad": 1.0}, "fixed": {"nope": 3.0}}, KeyError),
    ],
)
def test_bad_arguments(kwargs, err):
    raw, y = _sales("sqrt")
    res, f = _setup(["sqrt(ad)", "price", "promo"], raw, y)
    with pytest.raises(err):
        optimize_levers(res, f, raw, **kwargs)
