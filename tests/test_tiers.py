"""Unit tests for the 3-tier CSP / CSP+ / CSP-Ultra forecaster API."""

from __future__ import annotations

import numpy as np
import pytest

from csp_forecaster import CSP, CSPForecaster, CSPPlus, CSPUltra, PredictionInterval


def _seasonal_series(n: int = 180, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 100.0 + 0.15 * t + 10.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0.0, 1.5, size=n)


@pytest.mark.parametrize("mode", ["fast", "plus", "ultra"])
def test_three_tier_univariate_fit_forecast_and_run(mode: str):
    y = _seasonal_series(160, 12, seed=42)
    y_train, y_test = y[:140], y[140:]
    mdl = CSPForecaster(mode=mode, seasonal_period=12, alpha=0.1, random_state=42).fit(y_train)

    fc1 = mdl.forecast(h=1, alpha=0.1)
    assert isinstance(fc1, PredictionInterval)
    assert fc1.lower.shape == (1,) and fc1.upper.shape == (1,) and fc1.point.shape == (1,)
    assert np.all(np.isfinite(fc1.lower)) and np.all(np.isfinite(fc1.upper))
    assert float(fc1.lower[0]) <= float(fc1.upper[0]) + 1e-9

    fc4 = mdl.forecast(h=4, alpha=0.1)
    assert fc4.lower.shape == (4,)
    assert np.all(np.isfinite(fc4.lower)) and np.all(fc4.lower <= fc4.upper + 1e-9)

    res = mdl.run(y_test, alpha=[0.05, 0.1, 0.5], batch_size=5)
    assert isinstance(res, dict) and set(res.keys()) == {0.05, 0.1, 0.5}
    for a, pi in res.items():
        assert pi.lower.shape == (len(y_test),)
        assert np.all(np.isfinite(pi.lower)) and np.all(np.isfinite(pi.upper))
        assert np.all(pi.lower <= pi.upper + 1e-9)


def test_aliases_and_strict_causality():
    y = _seasonal_series(140, 12, seed=7)
    y_train, y_test = y[:120], y[120:]
    y_pert = y_test.copy()
    y_pert[10:] += 5e4

    for cls in (CSP, CSPPlus, CSPUltra):
        r1 = cls(seasonal_period=12, alpha=0.1, random_state=0).fit(y_train).run(y_test, batch_size=5)
        r2 = cls(seasonal_period=12, alpha=0.1, random_state=0).fit(y_train).run(y_pert, batch_size=5)
        np.testing.assert_allclose(r1.point[:10], r2.point[:10], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r1.lower[:10], r2.lower[:10], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r1.upper[:10], r2.upper[:10], rtol=1e-12, atol=1e-12)


def test_flat_series_and_invalid_mode():
    y_flat = np.full(80, 42.0, dtype=np.float64)
    for mode in ("fast", "plus", "ultra"):
        pi = CSPForecaster(mode=mode, seasonal_period=7).fit(y_flat).forecast(h=3, alpha=0.1)
        assert np.all(np.isfinite(pi.lower)) and np.all(np.isfinite(pi.upper))
        assert np.all(pi.lower <= pi.upper + 1e-9)

    with pytest.raises(ValueError):
        CSPForecaster(mode="unknown")
    with pytest.raises(RuntimeError):
        CSPForecaster().forecast(h=1)
