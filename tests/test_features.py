import numpy as np
import pytest

from regression import Features, condition_number, design_matrix, fit_ols, load_csv

rng = np.random.default_rng(0)
DATA = {
    "ad": rng.uniform(5, 50, 100),
    "price": rng.uniform(18, 25, 100),
    "promo": rng.binomial(1, 0.3, 100).astype(float),
    "week": np.arange(1.0, 101.0),
}


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("ad", lambda d: d["ad"]),
        ("ad^2", lambda d: d["ad"] ** 2),
        ("log(ad)", lambda d: np.log(d["ad"])),
        ("sqrt(price)", lambda d: np.sqrt(d["price"])),
        ("ad*promo", lambda d: d["ad"] * d["promo"]),
        ("log(ad)*promo", lambda d: np.log(d["ad"]) * d["promo"]),
        ("center(ad)^2", lambda d: (d["ad"] - d["ad"].mean()) ** 2),
        ("sin(week, 52)", lambda d: np.sin(2 * np.pi * d["week"] / 52)),
        ("cos(week,52)", lambda d: np.cos(2 * np.pi * d["week"] / 52)),
        ("(ad*promo)^2", lambda d: (d["ad"] * d["promo"]) ** 2),
        ("ad * price * promo", lambda d: d["ad"] * d["price"] * d["promo"]),
    ],
)
def test_expressions(expr, expected):
    f = Features.fit([expr], DATA)
    np.testing.assert_allclose(f.transform(DATA)[:, 0], expected(DATA))


def test_names_are_canonical():
    f = Features.fit(["ad", " log( ad ) ", "ad*promo", "cos(week,52)"], DATA)
    assert f.names == ("ad", "log(ad)", "ad*promo", "cos(week, 52)")
    assert f.columns == ("ad", "promo", "week")


def test_center_reuses_training_mean_on_new_data():
    f = Features.fit(["center(ad)^2"], DATA)
    new = {"ad": np.array([10.0, 40.0])}
    np.testing.assert_allclose(f.transform(new)[:, 0], (new["ad"] - DATA["ad"].mean()) ** 2)


def test_exact_column_name_wins():
    data = {"Unnamed: 0": np.arange(5.0), "x^2": np.ones(5)}
    f = Features.fit(["Unnamed: 0", "x^2"], data)
    assert f.columns == ("Unnamed: 0", "x^2")


@pytest.mark.parametrize(
    "expr, err",
    [
        ("evil(ad)", ValueError),
        ("__import__('os')", ValueError),
        ("ad^0", ValueError),
        ("ad^1.5", ValueError),
        ("ad +", ValueError),
        ("log(ad", ValueError),
        ("log(ad, 3)", ValueError),
        ("nope", KeyError),
    ],
)
def test_bad_expressions(expr, err):
    with pytest.raises(err):
        Features.fit([expr], DATA)


def test_domain_errors():
    with pytest.raises(ValueError, match="positive"):
        Features.fit(["log(promo)"], DATA)  # promo has zeros
    with pytest.raises(ValueError, match="duplicate"):
        Features.fit(["ad", "ad"], DATA)


def test_quadratic_fit_recovers_curve():
    x = DATA["ad"]
    y = 10 + 3 * x - 0.04 * x**2 + rng.normal(0, 1, x.size)
    f = Features.fit(["ad", "ad^2"], {"ad": x})
    A, names = design_matrix(f.transform({"ad": x}), f.names)
    res = fit_ols(A, y, names)
    lo, hi = res.conf_int().T
    assert np.all((lo < [10, 3, -0.04]) & ([10, 3, -0.04] < hi))


def test_centering_improves_conditioning():
    x = {"ad": DATA["ad"]}
    y = rng.normal(size=100)

    def cond(exprs):
        f = Features.fit(exprs, x)
        return condition_number(fit_ols(design_matrix(f.transform(x))[0], y), scale=True)

    assert cond(["center(ad)", "center(ad)^2", "center(ad)^3"]) < cond(["ad", "ad^2", "ad^3"]) / 10


def test_load_csv_with_expressions(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("ad,promo,unused,rev\n1,0,a,5\n2,1,b,\n4,1,c,9\n8,0,d,11\n")
    ds = load_csv(path, y="rev", x=["log(ad)", "ad*promo"])
    assert ds.x_names == ("log(ad)", "ad*promo")
    assert ds.n_dropped == 1  # missing rev; the non-numeric "unused" column is ignored
    np.testing.assert_allclose(ds.X[:, 0], np.log([1, 4, 8]))
    with pytest.raises(ValueError, match="also used"):
        load_csv(path, y="rev", x=["rev*ad"])
