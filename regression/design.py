"""Building the design matrix A from raw input columns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def design_matrix(
    X, names: Sequence[str] | None = None, intercept: bool = True
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Turn inputs X (n,) or (n, k) into the design matrix A and its column names.

    With intercept=True a column of ones named "const" is prepended, so A is (n, k+1).
    """
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2:
        raise ValueError(f"X must be 1-D or 2-D, got shape {X.shape}")

    n, k = X.shape
    names = tuple(names) if names is not None else tuple(f"x{j + 1}" for j in range(k))
    if len(names) != k:
        raise ValueError(f"got {len(names)} names for {k} columns")

    if intercept:
        return np.column_stack([np.ones(n), X]), ("const", *names)
    return X.copy(), names
