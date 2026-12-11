"""csp_forecaster -- Conformal Seasonal Pools (CSP, CSP+, CSP-Ultra)."""

from ._adapters import PredictionInterval
from .core import (
    DEFAULT_QUANTILE_LEVELS,
    ConformalSeasonalPool,
    PredictionResult,
    seasonal_candidates,
)
from .forecaster import CSP, CSPForecaster, CSPPlus, CSPUltra
from .nixtla import CSPModel

__all__ = [
    "ConformalSeasonalPool",
    "PredictionResult",
    "PredictionInterval",
    "DEFAULT_QUANTILE_LEVELS",
    "CSPModel",
    "CSPForecaster",
    "CSP",
    "CSPPlus",
    "CSPUltra",
    "seasonal_candidates",
    "__version__",
]
__version__ = "1.0.0"
