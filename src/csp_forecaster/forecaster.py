"""High-level 3-tier API for Conformal Seasonal Pools: CSP, CSP+, and CSP-Ultra."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._adapters import CSPAutoACF, PredictionInterval
from ._plus import CSPPlusEngine
from ._ultra import CSPUltraEngine

_MODES = {
    "fast": CSPAutoACF,
    "plus": CSPPlusEngine,
    "ultra": CSPUltraEngine,
}


def _make_lag_matrix(y: NDArray[np.float64], n_lags: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build strictly causal lag matrix X (col k = y[t-1-k]) and aligned targets y[L:]."""
    L = int(max(1, n_lags))
    if y.size <= L + 1:
        raise ValueError(f"Series length {y.size} must exceed lag count {L} + 1.")
    n = y.size - L
    X = np.column_stack([y[L - k - 1 : L - k - 1 + n] for k in range(L)])
    return X, y[L:]


class CSPForecaster:
    """Unified 3-tier Conformal Seasonal Pools forecaster.

    Parameters
    ----------
    mode : {"fast", "plus", "ultra"}, default "plus"
        Selects the accuracy / speed tier:

        - ``"fast"`` (**CSP**): pure NumPy, sub-second auto-ACF seasonal pools.
        - ``"plus"`` (**CSP+**): balanced multi-pool adaptive engine with
          volatility-scaled pools, lag-regression pools, near-tie combination,
          online level adjustment, and outer tail calibration.
        - ``"ultra"`` (**CSP-Ultra**): flagship engine adding multi-scale direct
          quantile gradient-boosted pools, lag-weighted pattern-KNN pools,
          robust winsorized level pools, and two-sided outer calibration.
    seasonal_period : int or "auto", default "auto"
        Declared seasonal cycle length ``m`` (e.g. ``12`` for monthly, ``24`` for
        hourly) or ``"auto"`` to discover the period from the series history.
    alpha : float, default 0.1
        Default miscoverage level (``0.1`` produces 90% prediction intervals).
    n_lags : int or None, default None
        Number of lag columns constructed automatically when calling ``fit(y)``
        with a 1D series. Defaults to ``min(max(seasonal_period, 12), n // 4)``.
    random_state : int or None, default 42
        Random seed for reproducible sampling.
    """

    def __init__(
        self,
        mode: str = "plus",
        seasonal_period: int | str = "auto",
        alpha: float = 0.1,
        n_lags: int | None = None,
        random_state: int | None = 42,
        **engine_kwargs: Any,
    ) -> None:
        key = str(mode).lower()
        if key not in _MODES:
            raise ValueError(f"mode must be one of {tuple(_MODES)}, got {mode!r}.")
        self.mode = key
        self.seasonal_period = seasonal_period
        self.alpha = float(alpha)
        self.n_lags = n_lags
        self.random_state = random_state
        self._engine_kwargs = dict(engine_kwargs)
        self._engine: Any = None
        self._history: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._lags: int = 1
        self._is_fitted: bool = False

    def fit(
        self,
        y_or_X: ArrayLike,
        y: ArrayLike | None = None,
    ) -> CSPForecaster:
        """Fit on either a 1D series ``fit(y)`` or a lag matrix ``fit(X, y)``."""
        if y is None:
            series = np.asarray(y_or_X, dtype=np.float64).ravel()
            if series.size < 6 or not np.all(np.isfinite(series)):
                raise ValueError("y must contain at least 6 finite observations.")
            if self.n_lags is not None:
                L = int(self.n_lags)
            elif isinstance(self.seasonal_period, int) and self.seasonal_period >= 2:
                L = min(max(self.seasonal_period, 12), max(2, series.size // 4))
            else:
                L = min(24, max(2, series.size // 4))
            L = max(2, min(L, series.size - 3))
            X_tr, y_tr = _make_lag_matrix(series, L)
            self._lags = L
            self._history = series.copy()
        else:
            X_tr = np.asarray(y_or_X, dtype=np.float64)
            if X_tr.ndim == 1:
                X_tr = X_tr.reshape(-1, 1)
            y_tr = np.asarray(y, dtype=np.float64).ravel()
            self._lags = int(X_tr.shape[1])
            self._history = np.concatenate([X_tr[0, ::-1], y_tr])

        cls = _MODES[self.mode]
        self._engine = cls(
            alpha=self.alpha,
            seasonal_period=self.seasonal_period,
            random_state=self.random_state,
            **self._engine_kwargs,
        )
        self._engine.fit(X_tr, y_tr)
        self._is_fitted = True
        return self

    def _check(self) -> None:
        if not self._is_fitted or self._engine is None:
            raise RuntimeError("Call fit() before predicting or updating.")

    def _next_row(self, history: NDArray[np.float64]) -> NDArray[np.float64]:
        return history[-self._lags :][::-1].reshape(1, -1)

    def predict(
        self,
        X_test: ArrayLike | None = None,
        alpha: float | None = None,
    ) -> PredictionInterval:
        """Predict intervals for the next step (when ``X_test is None``) or for ``X_test``."""
        self._check()
        a0 = self._engine.alpha
        try:
            self._engine.alpha = float(self.alpha if alpha is None else alpha)
            X = self._next_row(self._history) if X_test is None else np.asarray(X_test, dtype=np.float64)
            return self._engine.predict(X)
        finally:
            self._engine.alpha = a0

    def forecast(
        self,
        h: int = 1,
        alpha: float | None = None,
    ) -> PredictionInterval:
        """Produce an ``h``-step-ahead point and interval forecast without mutating state."""
        self._check()
        steps = int(h)
        if steps < 1:
            raise ValueError("h must be a positive integer.")
        if steps == 1:
            return self.predict(X_test=None, alpha=alpha)
        import copy as _copy

        eng = _copy.deepcopy(self._engine)
        eng.alpha = float(self.alpha if alpha is None else alpha)
        hist = self._history.copy()
        lo = np.empty(steps, dtype=np.float64)
        hi = np.empty(steps, dtype=np.float64)
        pt = np.empty(steps, dtype=np.float64)
        for i in range(steps):
            row = hist[-self._lags :][::-1].reshape(1, -1)
            pi = eng.predict(row)
            lo[i], hi[i], pt[i] = float(pi.lower[0]), float(pi.upper[0]), float(pi.point[0])
            eng.update(row, np.array([pt[i]], dtype=np.float64))
            hist = np.append(hist, pt[i])
        return PredictionInterval(lower=lo, upper=hi, point=pt)

    def update(
        self,
        y_or_X: ArrayLike,
        y_new: ArrayLike | None = None,
    ) -> CSPForecaster:
        """Update online state with newly observed values ``update(y_new)`` or ``update(X_new, y_new)``."""
        self._check()
        if y_new is None:
            vals = np.asarray(y_or_X, dtype=np.float64).ravel()
            if vals.size == 0:
                return self
            rows = []
            hist = self._history
            for v in vals:
                rows.append(hist[-self._lags :][::-1])
                hist = np.append(hist, float(v))
            X_u = np.vstack(rows)
            self._engine.update(X_u, vals)
            self._history = hist
        else:
            X_u = np.asarray(y_or_X, dtype=np.float64)
            vals = np.asarray(y_new, dtype=np.float64).ravel()
            self._engine.update(X_u, vals)
            self._history = np.concatenate([self._history, vals])
        return self

    def run(
        self,
        y_test: ArrayLike,
        alpha: float | Sequence[float] | None = None,
        batch_size: int = 10,
    ) -> PredictionInterval | dict[float, PredictionInterval]:
        """Strictly causal rolling-origin evaluation over ``y_test``."""
        self._check()
        yt = np.asarray(y_test, dtype=np.float64).ravel()
        b = int(max(1, batch_size))
        single = alpha is None or np.ndim(alpha) == 0
        alphas = (float(self.alpha if alpha is None else alpha),) if single else tuple(float(a) for a in alpha)
        n = yt.size
        lo = {a: np.empty(n, dtype=np.float64) for a in alphas}
        hi = {a: np.empty(n, dtype=np.float64) for a in alphas}
        pt = {a: np.empty(n, dtype=np.float64) for a in alphas}

        for s in range(0, n, b):
            e = min(s + b, n)
            # Build strictly causal batch lag matrix: row j sees y_test[:s+j]
            rows = []
            hist = self._history
            for j in range(s, e):
                rows.append(hist[-self._lags :][::-1])
                hist = np.append(hist, float(yt[j]))
            Xb = np.vstack(rows)
            for a in alphas:
                pi = self.predict(Xb, alpha=a)
                lo[a][s:e] = pi.lower
                hi[a][s:e] = pi.upper
                pt[a][s:e] = pi.point
            self.update(Xb, yt[s:e])

        if single:
            a0 = alphas[0]
            return PredictionInterval(lower=lo[a0], upper=hi[a0], point=pt[a0])
        return {a: PredictionInterval(lower=lo[a], upper=hi[a], point=pt[a]) for a in alphas}

    @property
    def choice_(self) -> dict[str, Any]:
        return getattr(self._engine, "choice_", {})


class CSP(CSPForecaster):
    """Fast pure-NumPy Conformal Seasonal Pools (``mode='fast'``)."""

    def __init__(self, seasonal_period: int | str = "auto", alpha: float = 0.1, **kwargs: Any) -> None:
        super().__init__(mode="fast", seasonal_period=seasonal_period, alpha=alpha, **kwargs)


class CSPPlus(CSPForecaster):
    """CSP+: Verified balanced adaptive multi-pool Conformal Seasonal Pools (``mode='plus'``)."""

    def __init__(self, seasonal_period: int | str = "auto", alpha: float = 0.1, **kwargs: Any) -> None:
        super().__init__(mode="plus", seasonal_period=seasonal_period, alpha=alpha, **kwargs)


class CSPUltra(CSPForecaster):
    """CSP-Ultra: Flagship multi-quantile & regime-adaptive Conformal Seasonal Pools (``mode='ultra'``)."""

    def __init__(self, seasonal_period: int | str = "auto", alpha: float = 0.1, **kwargs: Any) -> None:
        super().__init__(mode="ultra", seasonal_period=seasonal_period, alpha=alpha, **kwargs)
