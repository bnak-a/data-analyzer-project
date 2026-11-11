import numpy as np
from scipy.linalg import solve_triangular


def design_matrix(X):
    """Prepend a column of ones to X (n,) or (n, k) -> A (n, k+1)."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(len(X)), X])


def fit_ols(A, b):
    """Solve min ||A beta - b|| via reduced QR: R beta = Q^T b."""
    Q, R = np.linalg.qr(A, mode="reduced")  # Q: (n, p), R: (p, p)
    return solve_triangular(R, Q.T @ b, lower=False)


def simulate(beta_true, n=200, x_range=(0, 100), sigma=10.0, seed=0):
    """Generate revenue = beta0 + beta1 * ad_spend + noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(*x_range, size=n)
    A = design_matrix(x)
    b = A @ np.asarray(beta_true) + rng.normal(0, sigma, size=n)
    return x, A, b


if __name__ == "__main__":
    beta_true = [50.0, 3.2]
    x, A, b = simulate(beta_true)

    beta_hat = fit_ols(A, b)
    beta_ref, *_ = np.linalg.lstsq(A, b, rcond=None)

    print(f"true:      {beta_true}")
    print(f"QR fit:    {beta_hat.round(4)}")
    print(f"lstsq ref: {beta_ref.round(4)}")
    print(f"match:     {np.allclose(beta_hat, beta_ref)}")
