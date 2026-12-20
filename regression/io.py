"""CSV loading. pandas stays at this boundary: the engine only ever sees NumPy arrays."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd

from .features import Features, required_columns


@dataclass(frozen=True)
class Dataset:
    X: np.ndarray              # (n, k) input features, after transforms
    y: np.ndarray              # (n,) output column
    x_names: tuple[str, ...]   # one name per feature, e.g. "log(ad_spend)"
    y_name: str
    features: Features         # rebuilds X from raw columns, e.g. for prediction
    raw: Mapping[str, np.ndarray]  # untransformed input columns (same rows as X)
    n_dropped: int = 0         # rows removed for missing values

    def __post_init__(self):
        for arr in (self.X, self.y, *self.raw.values()):
            arr.setflags(write=False)


def list_columns(path: str | Path) -> list[str]:
    return list(pd.read_csv(path, nrows=0).columns)


def load_csv(path: str | Path, y: str, x: Sequence[str]) -> Dataset:
    """Read a CSV and build features from expressions such as "ad_spend", "log(ad_spend)"
    or "ad_spend*promo". Rows with a missing value in any column used are dropped."""
    df = pd.read_csv(path)
    x = list(x)

    if y not in df.columns:
        raise KeyError(f"output column {y!r} not in {path}. Available: {list(df.columns)}")
    raw = required_columns(x, list(df.columns))
    missing = [c for c in raw if c not in df.columns]
    if missing:
        raise KeyError(f"columns not in {path}: {missing}. Available: {list(df.columns)}")
    if y in raw:
        raise ValueError(f"output column {y!r} is also used as an input")

    sub = df[[*raw, y]]
    non_numeric = [c for c in sub.columns if not pd.api.types.is_numeric_dtype(sub[c])]
    if non_numeric:
        raise TypeError(f"non-numeric columns (encode them first): {non_numeric}")

    clean = sub.dropna()
    data = {c: clean[c].to_numpy(dtype=float) for c in raw}
    features = Features.fit(x, data)  # centers are learned on these (training) rows
    return Dataset(
        X=features.transform(data),
        y=clean[y].to_numpy(dtype=float),
        x_names=features.names,
        y_name=y,
        features=features,
        raw=MappingProxyType(data),
        n_dropped=len(sub) - len(clean),
    )
