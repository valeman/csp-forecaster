"""Core univariate rolling-origin adapters and auto-ACF season selection for CSP."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .core import ConformalSeasonalPool

VAL_ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass
class PredictionInterval:
    """Container for point forecasts and prediction intervals."""

    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    point: NDArray[np.float64]

    @property
    def width(self) -> NDArray[np.float64]:
        return self.upper - self.lower

    def covers(self, y_true: NDArray[np.float64]) -> NDArray[np.bool_]:
        y = np.asarray(y_true, dtype=np.float64)
        return (self.lower <= y) & (y <= self.upper)


def _diff_X(X: NDArray[np.float64]) -> NDArray[np.float64]:
    """Lag matrix of first differences from a lag matrix of levels."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    return X[:, :-1] - X[:, 1:]


def _wis(y, lower, upper, point, alphas) -> float:
    """Weighted Interval Score across central intervals and median point forecast."""
    s = 0.5 * np.abs(y - point)
    for j, a in enumerate(alphas):
        lo, hi = lower[j], upper[j]
        s = s + a / 2 * (
            (hi - lo)
            + 2 / a * np.maximum(lo - y, 0)
            + 2 / a * np.maximum(y - hi, 0)
        )
    return float(np.mean(s / (len(alphas) + 0.5)))


def acf_peak(
    y: NDArray[np.float64],
    lo: int = 2,
    min_cycles: int = 10,
    thr: float = 0.3,
    nmax: int = 5000,
) -> int | None:
    """Return the lag of the strongest autocorrelation peak, or None if below threshold."""
    y = np.asarray(y, dtype=np.float64)[-nmax:]
    y = y[np.isfinite(y)]
    n = len(y)
    hi = min(1440, n // min_cycles)
    if hi < lo + 1 or np.std(y) == 0:
        return None
    z = y - y.mean()
    f = np.fft.rfft(z, 2 * n)
    a = np.fft.irfft(f * np.conj(f))[: hi + 2]
    a = a / a[0]
    k = np.arange(lo, hi + 1)
    pk = [j for j in k if a[j] >= a[j - 1] and a[j] >= a[j + 1]]
    if not pk:
        return None
    j = max(pk, key=lambda idx: a[idx])
    return int(j) if a[j] >= thr else None


class _CSPBaseAdapter:
    """Strictly causal rolling-origin wrapper around ConformalSeasonalPool."""

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int | str = "auto",
        horizon_mode: str = "one_step",
        max_history: int | None = None,
        n_samples: int = 200,
        csp_params: dict[str, Any] | None = None,
        random_state: int | None = 42,
        lag1_col: int = 0,
        **kwargs: Any,
    ) -> None:
        self.alpha = float(alpha)
        self.horizon_mode = horizon_mode
        self.lag1_col = int(lag1_col)
        self._auto_period = isinstance(seasonal_period, str)
        if self._auto_period:
            if seasonal_period != "auto":
                raise ValueError(
                    f"seasonal_period must be an int >= 1 or 'auto', got {seasonal_period!r}."
                )
            seasonal_period = 1
        elif int(seasonal_period) < 1:
            raise ValueError(f"seasonal_period must be >= 1, got {seasonal_period}.")
        self.seasonal_period = int(seasonal_period)
        self._declared_period = int(seasonal_period)
        self.max_history = max_history
        self.n_samples = int(n_samples)
        self.csp_params = dict(csp_params or {})
        self.random_state = random_state
        self._model: ConformalSeasonalPool | None = None
        self._history: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._last_y: float | None = None
        self._is_fitted: bool = False

    def _build_model(self) -> ConformalSeasonalPool:
        params = dict(self.csp_params)
        params.setdefault("random_state", self.random_state)
        return ConformalSeasonalPool(**params)

    def _trim(self, history: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.max_history is not None and history.size > self.max_history:
            return history[-self.max_history :]
        return history

    @staticmethod
    def _clean_1d(y: NDArray[np.float64], name: str) -> NDArray[np.float64]:
        arr = np.asarray(y, dtype=np.float64).ravel()
        if np.isnan(arr).any():
            raise ValueError(f"NaN in {name}. Clean your data first.")
        return arr

    def _revealed_inside_batch(self, X_test: NDArray[np.float64]) -> NDArray[np.float64]:
        X_arr = np.asarray(X_test, dtype=np.float64)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if np.isnan(X_arr).any():
            raise ValueError("NaN in X_test. Clean your data first.")
        lag1 = X_arr[:, self.lag1_col]
        if self._last_y is not None and not np.isclose(
            lag1[0], self._last_y, rtol=1e-9, atol=1e-9
        ):
            raise ValueError(
                f"one_step mode expects column {self.lag1_col} of X to be lag-1: "
                f"row 0 holds {lag1[0]!r} vs last observed {self._last_y!r}."
            )
        return lag1[1:]

    def fit(self, X_train: NDArray[np.float64], y_train: NDArray[np.float64]) -> "_CSPBaseAdapter":
        y_arr = self._clean_1d(y_train, "y_train")
        if y_arr.size < 2:
            raise ValueError("CSP needs at least 2 training observations.")
        if self._auto_period:
            X_arr = np.asarray(X_train)
            m = int(X_arr.shape[1]) if X_arr.ndim == 2 else 1
            self.seasonal_period = m if (m >= 2 and y_arr.size >= 2 * m) else 1
        else:
            m = int(self._declared_period)
            self.seasonal_period = m if (m >= 2 and y_arr.size >= 2 * m) else 1
        self._model = self._build_model()
        self._history = self._trim(y_arr.copy())
        self._last_y = float(y_arr[-1])
        self._is_fitted = True
        return self

    def _forecast(self, history: NDArray[np.float64], horizon: int):
        assert self._model is not None
        self._model.fit(history, seasonal_period=self.seasonal_period)
        return self._model.predict(
            H=horizon,
            alpha=float(self.alpha),
            quantile_levels=[0.5],
            n_samples=self.n_samples,
        )

    def predict(self, X_test: NDArray[np.float64]) -> PredictionInterval:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before predict().")
        X_arr = np.asarray(X_test)
        n_steps = 1 if X_arr.ndim == 1 else int(X_arr.shape[0])
        if self.horizon_mode == "multi_step":
            res = self._forecast(self._history, n_steps)
            lower = np.asarray(res.lower, dtype=np.float64)
            upper = np.asarray(res.upper, dtype=np.float64)
            point = np.asarray(res.quantiles[0.5], dtype=np.float64)
        elif self._model is not None and self._model.mode != "legacy":
            revealed = self._revealed_inside_batch(X_test)
            full_hist = (
                np.concatenate([self._history, revealed])
                if revealed.size
                else self._history
            )
            a = float(self.alpha)
            taus = np.array([a / 2.0, 1.0 - a / 2.0, 0.5], dtype=np.float64)
            q = self._model._predict_fast_1step_batch(
                full_hist,
                self._history.shape[0],
                n_steps,
                self.seasonal_period,
                self.max_history,
                taus,
                self.n_samples,
            )
            lower, upper, point = q[0], q[1], q[2]
        else:
            revealed = self._revealed_inside_batch(X_test)
            lower = np.empty(n_steps)
            upper = np.empty(n_steps)
            point = np.empty(n_steps)
            for i in range(n_steps):
                history = self._trim(np.concatenate([self._history, revealed[:i]]))
                res = self._forecast(history, 1)
                lower[i], upper[i] = float(res.lower[0]), float(res.upper[0])
                point[i] = float(res.quantiles[0.5][0])
        lower, upper = np.minimum(lower, upper), np.maximum(lower, upper)
        return PredictionInterval(lower=lower, upper=upper, point=point)

    def predict_multi(
        self, X_test: NDArray[np.float64], alphas
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if not self._is_fitted or self._model is None:
            raise RuntimeError("Call fit() before predict_multi().")
        X_arr = np.asarray(X_test)
        n_steps = 1 if X_arr.ndim == 1 else int(X_arr.shape[0])
        K = len(alphas)
        taus = np.array(
            [float(a) / 2.0 for a in alphas]
            + [1.0 - float(a) / 2.0 for a in alphas]
            + [0.5],
            dtype=np.float64,
        )
        if self.horizon_mode != "multi_step" and self._model.mode != "legacy":
            revealed = self._revealed_inside_batch(X_test)
            full_hist = (
                np.concatenate([self._history, revealed])
                if revealed.size
                else self._history
            )
            q = self._model._predict_fast_1step_batch(
                full_hist,
                self._history.shape[0],
                n_steps,
                self.seasonal_period,
                self.max_history,
                taus,
                self.n_samples,
            )
            lo = np.minimum(q[:K], q[K : 2 * K])
            hi = np.maximum(q[:K], q[K : 2 * K])
            return lo, hi, q[-1]
        # Fallback for multi_step / legacy
        lo = np.empty((K, n_steps), dtype=np.float64)
        hi = np.empty((K, n_steps), dtype=np.float64)
        pt = np.empty(n_steps, dtype=np.float64)
        a0 = self.alpha
        try:
            for k, a in enumerate(alphas):
                self.alpha = float(a)
                pi = self.predict(X_test)
                lo[k], hi[k] = pi.lower, pi.upper
                if k == 0:
                    pt = pi.point
        finally:
            self.alpha = a0
        return lo, hi, pt

    def update(self, X_new: NDArray[np.float64], y_new: NDArray[np.float64]) -> None:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before update().")
        y_arr = self._clean_1d(y_new, "y_new")
        self._history = self._trim(np.concatenate([self._history, y_arr]))
        if y_arr.size:
            self._last_y = float(y_arr[-1])


class CSPAutoACF:
    """Fast auto-ACF Conformal Seasonal Pools engine (level vs diff + ACF peak)."""

    def __init__(
        self,
        alpha: float = 0.1,
        seasonal_period: int | str = "auto",
        max_history: int | None = None,
        n_samples: int = 200,
        csp_params: dict[str, Any] | None = None,
        random_state: int | None = 42,
        lag1_col: int = 0,
        val_share: float = 0.2,
        val_max: int = 1000,
        val_batch: int = 10,
        **kwargs: Any,
    ) -> None:
        self.alpha = float(alpha)
        self.seasonal_period = seasonal_period
        self.max_history = max_history
        self.n_samples = int(n_samples)
        self.csp_params = dict(csp_params or {})
        self.random_state = random_state
        self.lag1_col = int(lag1_col)
        self.val_share = float(val_share)
        self.val_max = int(val_max)
        self.val_batch = int(val_batch)
        self.inner: Any = None
        self.mode_: str = "level"
        self.choice_: dict[str, Any] = {}
        self._is_fitted: bool = False
        self._ytr: NDArray[np.float64] = np.array([], dtype=np.float64)

    def _make(self, season: int, alpha: float) -> _CSPBaseAdapter:
        return _CSPBaseAdapter(
            alpha=alpha,
            seasonal_period=int(season),
            max_history=self.max_history,
            n_samples=self.n_samples,
            csp_params=self.csp_params,
            random_state=self.random_state,
            lag1_col=self.lag1_col,
        )

    @staticmethod
    def _target(mode: str, X, y):
        if mode == "level":
            return (
                np.asarray(X, dtype=np.float64),
                np.asarray(y, dtype=np.float64),
                np.zeros(len(y)),
            )
        base = np.asarray(X, dtype=np.float64)[:, 0]
        return _diff_X(X), np.asarray(y, dtype=np.float64) - base, base

    def _candidates(self, m: int, h: int) -> list[int]:
        c = {1, m}
        if m >= 96 and m % 24 == 0 and m // 24 >= 4:
            c.add(m // 24)
        p = acf_peak(self._ytr[:h])
        if p and p <= h // 2:
            c.add(p)
        return sorted(x for x in c if x <= h // 2)

    def _score(self, mode: str, season: int, X, y, v: int) -> float:
        Xt, yt, bt = self._target(mode, X, y)
        n = len(yt)
        a0 = n - v
        base = self._make(season, VAL_ALPHAS[0])
        base.fit(Xt[:a0], yt[:a0])
        if hasattr(base, "predict_multi"):
            if v <= 1 or np.array_equal(Xt[a0 + 1 : a0 + v, self.lag1_col], yt[a0 : a0 + v - 1]):
                lo, hi, pt = base.predict_multi(Xt[a0 : a0 + v], VAL_ALPHAS)
            else:
                lo = np.empty((len(VAL_ALPHAS), v))
                hi = np.empty((len(VAL_ALPHAS), v))
                pt = np.empty(v)
                for s in range(0, v, self.val_batch):
                    e = min(s + self.val_batch, v)
                    Xb, yb = Xt[a0 + s : a0 + e], yt[a0 + s : a0 + e]
                    lo[:, s:e], hi[:, s:e], pt[s:e] = base.predict_multi(Xb, VAL_ALPHAS)
                    base.update(Xb, yb)
        else:
            lo = np.empty((len(VAL_ALPHAS), v))
            hi = np.empty((len(VAL_ALPHAS), v))
            pt = np.empty(v)
            models = [copy.deepcopy(base) for _ in VAL_ALPHAS]
            for k, a in enumerate(VAL_ALPHAS):
                models[k].alpha = a
            for s in range(0, v, self.val_batch):
                e = min(s + self.val_batch, v)
                Xb, yb = Xt[a0 + s : a0 + e], yt[a0 + s : a0 + e]
                for k, mdl in enumerate(models):
                    pi = mdl.predict(Xb)
                    lo[k, s:e], hi[k, s:e] = pi.lower, pi.upper
                    if k == 0:
                        pt[s:e] = pi.point
                for mdl in models:
                    mdl.update(Xb, yb)
        b = bt[a0:]
        return _wis(y[a0:], lo + b, hi + b, pt + b, VAL_ALPHAS)

    def fit(self, X_train: NDArray[np.float64], y_train: NDArray[np.float64]) -> "CSPAutoACF":
        X = np.asarray(X_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64).ravel()
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        self._ytr = y.copy()
        h = len(y)
        if isinstance(self.seasonal_period, str):
            m = int(X.shape[1]) if X.shape[1] >= 2 else 1
        else:
            m = int(self.seasonal_period)
        modes = ["level"] + (["diff"] if X.shape[1] >= 2 else [])
        v = int(min(self.val_max, h // 5))
        scores: dict[tuple[str, int], float] = {}
        if v >= 20:
            for mode in modes:
                for c in self._candidates(m, h - v):
                    try:
                        scores[(mode, c)] = self._score(mode, c, X, y, v)
                    except Exception:
                        scores[(mode, c)] = np.inf
        if scores and np.isfinite(min(scores.values())):
            mode, season = min(scores, key=lambda k: (scores[k], k[1], k[0] != "level"))
        else:
            mode, season = "level", m
        self.mode_ = mode
        self.choice_ = {
            "mode": mode,
            "season": int(season),
            "declared": int(m),
            "val_points": v,
            "scores": {f"{k[0]}_{k[1]}": float(s) for k, s in scores.items()},
        }
        Xt, yt, _ = self._target(mode, X, y)
        self.inner = self._make(season, self.alpha)
        self.inner.fit(Xt, yt)
        self._is_fitted = True
        return self

    def predict(self, X_test: NDArray[np.float64]) -> PredictionInterval:
        if not self._is_fitted or self.inner is None:
            raise RuntimeError("Call fit() before predict().")
        self.inner.alpha = self.alpha
        X = np.asarray(X_test, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if self.mode_ == "level":
            return self.inner.predict(X)
        pi = self.inner.predict(_diff_X(X))
        b = X[:, self.lag1_col]
        return PredictionInterval(
            lower=np.asarray(pi.lower) + b,
            upper=np.asarray(pi.upper) + b,
            point=np.asarray(pi.point) + b,
        )

    def update(self, X_new: NDArray[np.float64], y_new: NDArray[np.float64]) -> None:
        if self.inner is None:
            raise RuntimeError("Call fit() before update().")
        X = np.asarray(X_new, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        y = np.asarray(y_new, dtype=np.float64).ravel()
        if self.mode_ == "level":
            self.inner.update(X, y)
        else:
            self.inner.update(_diff_X(X), y - X[:, self.lag1_col])
