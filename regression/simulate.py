"""Synthetic data with a known beta, for validation and the coverage study."""

from __future__ import annotations

import numpy as np

from .design import design_matrix


def simulate_linear(beta_true, n=200, x_range=(0.0, 100.0), sigma=10.0, seed=0):
    """y = A @ beta_true + N(0, sigma^2), with inputs drawn Uniform(x_range).

    beta_true = [intercept, b1, ..., bk] sets k = len(beta_true) - 1 input columns.
    Returns (X, A, y).
    """
    beta_true = np.asarray(beta_true, dtype=float)
    k = beta_true.size - 1
    rng = np.random.default_rng(seed)
    X = rng.uniform(*x_range, size=(n, k))
    A, _ = design_matrix(X)
    y = A @ beta_true + rng.normal(0.0, sigma, size=n)
    return X, A, y
