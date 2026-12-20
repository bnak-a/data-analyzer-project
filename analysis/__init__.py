"""Per-stock strategy effectiveness: fit GBM, simulate, grade with QR, adjust from residuals."""

from .adjust import ResidualModel, adjust_positions, fit_residual_model, residual_features
from .demo_data import demo_prices
from .grade import Grade, grade
from .pipeline import evaluate_stock, trading_hours_only

__all__ = ["Grade", "ResidualModel", "adjust_positions", "demo_prices",
           "evaluate_stock", "fit_residual_model", "grade", "residual_features",
           "trading_hours_only"]
