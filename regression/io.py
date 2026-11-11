"""CSV loading. pandas stays at this boundary: the engine only ever sees NumPy arrays."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray              # (n, k) input columns
    y: np.ndarray              # (n,) output column
    x_names: tuple[str, ...]
    y_name: str
    n_dropped: int = 0         # rows removed for missing values

    def __post_init__(self):
        for arr in (self.X, self.y):
            arr.setflags(write=False)


def list_columns(path: str | Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def load_csv(path: str | Path, y: str, x: Sequence[str]) -> Dataset:
    """Read a CSV, keep the chosen input columns and output column, and drop rows with NaNs."""
    df = pd.read_csv(path)
    x = list(x)

    missing = [c for c in [*x, y] if c not in df.columns]
    if missing:
        raise KeyError(f"columns not in {path}: {missing}. Available: {list(df.columns)}")
    if y in x:
        raise ValueError(f"output column {y!r} is also listed as an input")

    sub = df[[*x, y]]
    non_numeric = [c for c in sub.columns if not pd.api.types.is_numeric_dtype(sub[c])]
    if non_numeric:
        raise TypeError(f"non-numeric columns (encode them first): {non_numeric}")

    clean = sub.dropna()
    return Dataset(
        X=clean[x].to_numpy(dtype=float),
        y=clean[y].to_numpy(dtype=float),
        x_names=tuple(x),
        y_name=y,
        n_dropped=len(sub) - len(clean),
    )
