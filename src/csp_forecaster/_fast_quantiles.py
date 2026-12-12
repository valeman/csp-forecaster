"""Bit-exact C-speed rolling quantile pools using stdlib bisect + deque."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from contextlib import contextmanager
import atexit
import multiprocessing as _mp
import os as _os
from typing import Sequence

import numpy as np


_GBQ_POOL = None
_GBQ_POOL_WORKERS = 0


def _gbq_fit_worker(args):
    tau, F, t, max_iter, min_samples_leaf = args
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        from contextlib import nullcontext as threadpool_limits
    with fast_pinball_leaf_quantile(), threadpool_limits(limits=1):
        return HGB(
            loss="quantile",
            quantile=float(tau),
            max_iter=int(max_iter),
            max_depth=3,
            learning_rate=0.1,
            min_samples_leaf=int(min_samples_leaf),
            early_stopping=False,
            random_state=0,
        ).fit(F, t)


def _get_gbq_pool(n_workers: int):
    global _GBQ_POOL, _GBQ_POOL_WORKERS
    if _GBQ_POOL is not None and _GBQ_POOL_WORKERS == n_workers:
        return _GBQ_POOL
    if _GBQ_POOL is not None:
        try:
            _GBQ_POOL.close()
            _GBQ_POOL.join()
        except Exception:
            pass
    ctx = _mp.get_context("fork")
    _GBQ_POOL = ctx.Pool(processes=n_workers)
    _GBQ_POOL_WORKERS = n_workers
    atexit.register(_shutdown_gbq_pool)
    return _GBQ_POOL


def _shutdown_gbq_pool():
    global _GBQ_POOL, _GBQ_POOL_WORKERS
    if _GBQ_POOL is not None:
        try:
            _GBQ_POOL.close()
            _GBQ_POOL.join()
        except Exception:
            pass
        _GBQ_POOL = None
        _GBQ_POOL_WORKERS = 0


def fit_gbq_quantiles(F: np.ndarray, t: np.ndarray, taus, max_iter: int, min_samples_leaf: int):
    """Bit-exact HGB quantile fitter. Uses 1-core fast_pinball by default; forks across
    workers when CSP_N_JOBS > 1 on POSIX MainProcess."""
    F_c = np.ascontiguousarray(F, dtype=np.float64)
    tasks = [(float(tau), F_c, t, max_iter, min_samples_leaf) for tau in taus]
    n_jobs = 1
    env = _os.environ.get("CSP_N_JOBS")
    if env is not None:
        try:
            n_jobs = max(1, int(env))
        except ValueError:
            n_jobs = 1
    if (
        n_jobs > 1
        and hasattr(_os, "fork")
        and _mp.current_process().name == "MainProcess"
        and len(tasks) > 1
    ):
        nw = min(n_jobs, len(tasks), _os.cpu_count() or 1)
        if nw > 1:
            pool = _get_gbq_pool(nw)
            return pool.map(_gbq_fit_worker, tasks)
    return [_gbq_fit_worker(task) for task in tasks]


def fast_1d_quantile(a: np.ndarray, q: float) -> np.float64:
    """Bit-exact 1D linear quantile matching NumPy 2.x np.percentile(..., axis=0) via np.partition."""
    n = a.shape[0]
    if n == 1:
        return np.float64(a[0])
    pos = (n - 1) * q
    lo = int(pos)
    if lo >= n - 1:
        return np.float64(np.max(a))
    if lo <= 0 and pos == 0.0:
        return np.float64(np.min(a))
    frac = pos - lo
    if frac == 0.0:
        return np.float64(np.partition(a, lo)[lo])
    p = np.partition(a, (lo, lo + 1))
    va = float(p[lo])
    vb = float(p[lo + 1])
    return np.float64(vb - (1.0 - frac) * (vb - va) if frac >= 0.5 else va + frac * (vb - va))


@contextmanager
def fast_pinball_leaf_quantile():
    """Scoped context manager replacing sklearn PinballLoss np.percentile dispatch with bit-exact np.partition."""
    try:
        from sklearn._loss.loss import PinballLoss
    except Exception:
        yield
        return
    orig = PinballLoss.fit_intercept_only

    def _fast_fit_intercept(self, y_true, sample_weight=None):
        if sample_weight is None and getattr(y_true, "ndim", 0) == 1:
            return fast_1d_quantile(y_true, self.closs.quantile)
        return orig(self, y_true, sample_weight)

    PinballLoss.fit_intercept_only = _fast_fit_intercept
    try:
        yield
    finally:
        PinballLoss.fit_intercept_only = orig


def _lerp_sorted(srt: list[float], qs: Sequence[float]) -> np.ndarray:
    """Linear-interpolated quantiles matching NumPy 2.x np.quantile(..., method='linear')."""
    n = len(srt)
    out = np.empty(len(qs), dtype=np.float64)
    if n == 0:
        out.fill(np.nan)
        return out
    if n == 1:
        out.fill(srt[0])
        return out
    nm1 = n - 1
    for i, q in enumerate(qs):
        if q <= 0.0:
            out[i] = srt[0]
        elif q >= 1.0:
            out[i] = srt[nm1]
        else:
            pos = nm1 * q
            lo = int(pos)
            if lo >= nm1:
                out[i] = srt[nm1]
            else:
                frac = pos - lo
                a = srt[lo]
                b = srt[lo + 1]
                if frac == 0.0:
                    out[i] = a
                elif frac >= 0.5:
                    out[i] = b - (1.0 - frac) * (b - a)
                else:
                    out[i] = a + frac * (b - a)
    return out


def _lerp_one(srt: list[float], q: float) -> float:
    """Single linear-interpolated quantile matching NumPy 2.x np.quantile."""
    n = len(srt)
    if n == 1:
        return srt[0]
    if q <= 0.0:
        return srt[0]
    nm1 = n - 1
    if q >= 1.0:
        return srt[nm1]
    pos = nm1 * q
    lo = int(pos)
    if lo >= nm1:
        return srt[nm1]
    frac = pos - lo
    a = srt[lo]
    b = srt[lo + 1]
    if frac == 0.0:
        return a
    if frac >= 0.5:
        return b - (1.0 - frac) * (b - a)
    return a + frac * (b - a)


class RollingQuantile:
    """Exact sliding-window sorted buffer of capacity ``maxlen``."""

    __slots__ = ("maxlen", "buf", "srt")

    def __init__(self, init_vals, maxlen: int) -> None:
        self.maxlen = int(maxlen)
        vals = [float(v) for v in init_vals[-self.maxlen :]] if len(init_vals) else []
        self.buf: deque[float] = deque(vals)
        self.srt: list[float] = sorted(vals)

    def push(self, val: float) -> None:
        v = float(val)
        buf = self.buf
        srt = self.srt
        if len(buf) >= self.maxlen:
            old = buf.popleft()
            del srt[bisect_left(srt, old)]
        buf.append(v)
        insort(srt, v)

    def quantiles(self, qs: Sequence[float]) -> np.ndarray:
        return _lerp_sorted(self.srt, qs)

    def quantile(self, q: float) -> float:
        return _lerp_one(self.srt, q)

    def __len__(self) -> int:
        return len(self.srt)


class RegimeRollingQuantile:
    """Exact sliding-window global + per-regime sorted buffers (for CondPool/LevPool/RobLevPool)."""

    __slots__ = ("maxlen", "buf_z", "buf_g", "srt", "by_g")

    def __init__(self, z_vals, g_vals, maxlen: int) -> None:
        self.maxlen = int(maxlen)
        zs = [float(v) for v in z_vals[-self.maxlen :]] if len(z_vals) else []
        gs = [int(g) for g in g_vals[-self.maxlen :]] if len(g_vals) else []
        self.buf_z: deque[float] = deque(zs)
        self.buf_g: deque[int] = deque(gs)
        self.srt: list[float] = sorted(zs)
        by_g: dict[int, list[float]] = {}
        for z, g in zip(zs, gs):
            lst = by_g.get(g)
            if lst is None:
                by_g[g] = [z]
            else:
                lst.append(z)
        for lst in by_g.values():
            lst.sort()
        self.by_g = by_g

    def push(self, z_val: float, g_val: int) -> None:
        z = float(z_val)
        g = int(g_val)
        buf_z = self.buf_z
        buf_g = self.buf_g
        srt = self.srt
        by_g = self.by_g
        if len(buf_z) >= self.maxlen:
            old_z = buf_z.popleft()
            old_g = buf_g.popleft()
            del srt[bisect_left(srt, old_z)]
            glst = by_g[old_g]
            del glst[bisect_left(glst, old_z)]
        buf_z.append(z)
        buf_g.append(g)
        insort(srt, z)
        glst = by_g.get(g)
        if glst is None:
            by_g[g] = [z]
        else:
            insort(glst, z)

    def shrunk_quantiles(self, cur_g: int, qs: Sequence[float], minq: int = 10) -> np.ndarray:
        qa = _lerp_sorted(self.srt, qs)
        if cur_g == 0:
            return qa
        glst = self.by_g.get(cur_g)
        if glst is None:
            return qa
        m = len(glst)
        if m < minq:
            return qa
        shk_eff = 30 if len(self.srt) < 300 else 15
        w = m / (m + shk_eff)
        return w * _lerp_sorted(glst, qs) + (1.0 - w) * qa
