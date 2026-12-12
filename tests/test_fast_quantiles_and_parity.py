"""Regression tests for bit-exact rolling quantile pools and fast path parity."""

from __future__ import annotations

import numpy as np
import pytest

from csp_forecaster import CSP, CSPPlus, CSPUltra
from csp_forecaster._adapters import _CSPBaseAdapter
from csp_forecaster._fast_quantiles import RegimeRollingQuantile, RollingQuantile, fast_1d_quantile


def test_rolling_quantile_matches_numpy_exact():
    rng = np.random.default_rng(123)
    stream = np.concatenate([rng.normal(0.0, 5.0, 120), np.array([1.0, 1.0, 1.0, -2.0, -2.0]), rng.normal(0.0, 1.0, 80)])
    qs = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99, 0.995)
    pool = 40
    rq = RollingQuantile(stream[:15], pool)
    buf = list(stream[:15])
    for v in stream[15:]:
        buf.append(float(v))
        buf = buf[-pool:]
        rq.push(float(v))
        got = rq.quantiles(qs)
        ref = np.quantile(np.asarray(buf, dtype=np.float64), qs)
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-13)
        assert abs(rq.quantile(0.95) - float(np.quantile(buf, 0.95))) <= 1e-13


def test_regime_rolling_quantile_matches_numpy_exact():
    rng = np.random.default_rng(456)
    zs = rng.normal(0.0, 2.0, 150)
    gs = rng.choice([-2, -1, 0, 1, 2], size=150)
    qs = (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)
    pool = 60
    rq = RegimeRollingQuantile(zs[:20], gs[:20], pool)
    bz, bg = list(zs[:20]), list(gs[:20])
    for z, g in zip(zs[20:], gs[20:]):
        bz.append(float(z)); bg.append(int(g))
        bz = bz[-pool:]; bg = bg[-pool:]
        rq.push(float(z), int(g))
        cur_g = int(g)
        got = rq.shrunk_quantiles(cur_g, qs, minq=10)
        za = np.asarray(bz, dtype=np.float64)
        ga = np.asarray(bg, dtype=int)
        qa = np.quantile(za, qs)
        if cur_g == 0 or int(np.sum(ga == cur_g)) < 10:
            ref = qa
        else:
            zc = za[ga == cur_g]
            m = len(zc)
            shk = 30 if len(za) < 300 else 15
            w = m / (m + shk)
            ref = w * np.quantile(zc, qs) + (1.0 - w) * qa
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-13)


def test_fast_1d_quantile_matches_percentile_exact():
    rng = np.random.default_rng(789)
    for n in (1, 2, 3, 15, 16, 100, 357):
        a = rng.normal(size=n)
        for q in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0):
            got = float(fast_1d_quantile(a, q))
            ref = float(np.percentile(a, 100.0 * q, axis=0))
            assert abs(got - ref) <= 1e-14


def test_base_adapter_predict_multi_matches_sequential_predict():
    rng = np.random.default_rng(99)
    t = np.arange(320, dtype=np.float64)
    y = 50.0 + 8.0 * np.sin(2.0 * np.pi * t / 12) + rng.normal(0.0, 1.0, len(t))
    L = 12
    X = np.column_stack([y[L - k - 1 : L - k - 1 + len(y) - L] for k in range(L)])
    yt = y[L:]
    X_tr, y_tr, X_te = X[:250], yt[:250], X[250:270]
    alphas = (0.05, 0.1, 0.5)

    m_multi = _CSPBaseAdapter(alpha=alphas[0], seasonal_period=12, random_state=42).fit(X_tr, y_tr)
    lo, hi, pt = m_multi.predict_multi(X_te, alphas)

    for k, a in enumerate(alphas):
        m_seq = _CSPBaseAdapter(alpha=a, seasonal_period=12, random_state=42).fit(X_tr, y_tr)
        pi = m_seq.predict(X_te)
        np.testing.assert_allclose(lo[k], pi.lower, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(hi[k], pi.upper, rtol=0.0, atol=1e-12)
        if k == 0:
            np.testing.assert_allclose(pt, pi.point, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("cls", [CSP, CSPPlus, CSPUltra])
def test_three_tiers_deterministic_and_finite_after_speedup(cls):
    rng = np.random.default_rng(17)
    t = np.arange(260, dtype=np.float64)
    y = 20.0 + 0.05 * t + 5.0 * np.sin(2.0 * np.pi * t / 12) + rng.normal(0.0, 0.8, len(t))
    r1 = cls(seasonal_period=12, alpha=0.1, random_state=42).fit(y[:220]).run(y[220:], alpha=(0.05, 0.1, 0.5))
    r2 = cls(seasonal_period=12, alpha=0.1, random_state=42).fit(y[:220]).run(y[220:], alpha=(0.05, 0.1, 0.5))
    for a in (0.05, 0.1, 0.5):
        np.testing.assert_array_equal(r1[a].lower, r2[a].lower)
        np.testing.assert_array_equal(r1[a].upper, r2[a].upper)
        np.testing.assert_array_equal(r1[a].point, r2[a].point)
        assert np.all(np.isfinite(r1[a].lower)) and np.all(np.isfinite(r1[a].upper))
        assert np.all(r1[a].lower <= r1[a].upper + 1e-12)
