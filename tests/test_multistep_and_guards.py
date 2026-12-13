"""Tests for LogHoltRobPool positivity guard and direct H > 1 multi-step conformal calibration."""

from __future__ import annotations

import numpy as np
import pytest

from csp_forecaster import CSP, CSPPlus, CSPUltra


def test_ultra_positivity_guard_late_zero():
    """Regression test for project_tycho-style series: positive train prefix, zero in late tail."""
    rng = np.random.default_rng(7)
    n = 300
    t = np.arange(n, dtype=np.float64)
    # Exponentially growing positive series for first 85%, then zeros in late validation tail
    y = np.exp(0.015 * t + rng.normal(0.0, 0.05, size=n)) * 10.0
    y[-25:] = 0.0

    mdl = CSPUltra(seasonal_period=12, alpha=0.05, random_state=42).fit(y)
    pi1 = mdl.predict()
    assert np.all(np.isfinite(pi1.lower))
    assert np.all(np.isfinite(pi1.upper))
    assert np.all(np.isfinite(pi1.point))
    assert float(pi1.lower[0]) <= float(pi1.point[0]) <= float(pi1.upper[0])
    assert mdl.choice_.get("mode") != "lh"


@pytest.mark.parametrize("cls", [CSP, CSPPlus, CSPUltra])
def test_multistep_widens_on_random_walk(cls):
    """Multi-step intervals must widen with horizon on a random walk instead of collapsing."""
    rng = np.random.default_rng(123)
    y = np.cumsum(rng.normal(0.0, 1.0, size=300))
    mdl = cls(seasonal_period=1, alpha=0.05, random_state=42).fit(y)

    pi = mdl.forecast(h=24, alpha=0.05)
    assert pi.lower.shape == (24,)
    assert pi.upper.shape == (24,)
    assert pi.point.shape == (24,)
    assert np.all(np.isfinite(pi.lower)) and np.all(np.isfinite(pi.upper)) and np.all(np.isfinite(pi.point))
    assert np.all(pi.lower <= pi.point + 1e-12)
    assert np.all(pi.point <= pi.upper + 1e-12)

    widths = pi.upper - pi.lower
    # Horizon 20..24 must be substantially wider than horizon 1..3 on a random walk
    assert float(np.mean(widths[-5:])) > 1.8 * float(np.mean(widths[:3]))


@pytest.mark.parametrize("cls", [CSP, CSPPlus, CSPUltra])
def test_multistep_quantiles_monotonic_and_h1_consistent(cls):
    """Quantile grid must be strictly monotonic across alphas and match predict() at h=1."""
    rng = np.random.default_rng(99)
    t = np.arange(260, dtype=np.float64)
    y = 50.0 + 15.0 * np.sin(2.0 * np.pi * t / 24.0) + rng.normal(0.0, 2.0, size=260)
    mdl_a = cls(seasonal_period=24, alpha=0.1, random_state=42).fit(y)
    mdl_b = cls(seasonal_period=24, alpha=0.1, random_state=42).fit(y)

    pi_h1 = mdl_a.predict(alpha=0.05)
    pi_h12 = mdl_b.forecast(h=12, alpha=0.05)
    assert np.isclose(pi_h12.lower[0], pi_h1.lower[0], atol=1e-12)
    assert np.isclose(pi_h12.upper[0], pi_h1.upper[0], atol=1e-12)

    qs = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99)
    grid = mdl_b.forecast_quantiles(h=12, quantiles=qs)
    mat = np.vstack([grid[q] for q in qs])
    assert mat.shape == (len(qs), 12)
    assert np.all(np.isfinite(mat))
    assert np.all(np.diff(mat, axis=0) >= -1e-12)


def test_multistep_short_and_constant_series_no_crash():
    """Short M3-style series and flat/constant series must never crash or produce NaN."""
    y_short = np.array([10.0, 12.0, 11.5, 13.0, 14.2, 13.8, 15.1, 16.0, 15.7, 17.2, 18.0, 19.1, 18.5, 20.0])
    mdl_s = CSPPlus(seasonal_period=1, alpha=0.05, random_state=42).fit(y_short)
    pi_s = mdl_s.forecast(h=6, alpha=0.05)
    assert np.all(np.isfinite(pi_s.lower)) and np.all(np.isfinite(pi_s.upper))
    assert np.all(pi_s.upper > pi_s.lower)

    y_flat = np.full(80, 42.0)
    mdl_f = CSPPlus(seasonal_period=12, alpha=0.05, random_state=42).fit(y_flat)
    pi_f = mdl_f.forecast(h=12, alpha=0.05)
    assert np.all(np.isfinite(pi_f.lower)) and np.all(np.isfinite(pi_f.upper))
    assert np.all(pi_f.lower <= pi_f.point) and np.all(pi_f.point <= pi_f.upper)
