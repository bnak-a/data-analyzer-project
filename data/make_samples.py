"""Rebuild the sample CSVs in data/. Every file has a known true model, so fits can be checked.

    .venv/bin/python data/make_samples.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent
N = 156  # three years of weekly data


def sample_sales(seed=42):
    """Linear in ad spend, with noise whose sd grows with ad spend (Breusch-Pagan should fire).

    revenue = 120 + 4.0*ad_spend - 3.0*price + 25*promo + N(0, (2 + 0.4*ad_spend)^2)
    """
    rng = np.random.default_rng(seed)
    ad = rng.uniform(5, 50, N).round(2)
    price = rng.uniform(18, 25, N).round(2)
    promo = rng.binomial(1, 0.25, N)
    revenue = (120 + 4.0 * ad - 3.0 * price + 25 * promo + rng.normal(0, 2 + 0.4 * ad)).round(2)
    revenue[[10, 70]] = np.nan
    return pd.DataFrame({"week": np.arange(1, N + 1), "ad_spend": ad, "price": price,
                         "promo": promo, "revenue": revenue})


def sample_sales_diminishing(seed=7):
    """Diminishing returns to ads, so profit has an interior optimum.

    revenue = 100 + 12*sqrt(ad_spend) - 3.0*price + 25*promo + N(0, 6^2)
    With ad cost 1 per unit: d/da [12 sqrt(a) - a] = 0  =>  a* = 36.
    """
    rng = np.random.default_rng(seed)
    ad = rng.uniform(5, 60, N).round(2)
    price = rng.uniform(18, 25, N).round(2)
    promo = rng.binomial(1, 0.25, N)
    revenue = (100 + 12 * np.sqrt(ad) - 3.0 * price + 25 * promo + rng.normal(0, 6, N)).round(2)
    return pd.DataFrame({"week": np.arange(1, N + 1), "ad_spend": ad, "price": price,
                         "promo": promo, "revenue": revenue})


if __name__ == "__main__":
    for name, df in [("sample_sales", sample_sales()),
                     ("sample_sales_diminishing", sample_sales_diminishing())]:
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"wrote data/{name}.csv  ({len(df)} rows)")
