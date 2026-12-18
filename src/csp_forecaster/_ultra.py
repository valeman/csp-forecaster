"""CSP-Ultra (CSPUltraEngine): Flagship multi-quantile & regime-adaptive Conformal Seasonal Pools (bit-exact accelerated)."""

from __future__ import annotations

import copy

import numpy as np
from ._adapters import CSPAutoACF, PredictionInterval, VAL_ALPHAS, _diff_X, _wis
from ._fast_quantiles import RegimeRollingQuantile, RollingQuantile, _lerp_sorted, fit_gbq_quantiles


CAL_ON = True
CAL_MIN_ALPHA = 0.10
GRID = tuple(float(g) for g in np.round(np.arange(0.2, 0.951, 0.025), 3))
OUTER_CAL = True
GRID_OUT = (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.125, 0.15, 0.175)
MAX_SHIFT = 0.50
EWM_A = (0.5, 0.15)
AR_ON = True
AR_MARGIN = 0.99
SC_A = (1.0, 0.5, 0.15, 0.05)
ACI_ON = True; ACI_G = 0.02; ACI_LO = 0.75; ACI_HI = 2.5
COMB_ON = True; COMB_MARGIN = 1.03
QR_ON = True
FAST_SCORE = True
AR_MAX_FLAT = 0.7


def _ewm_base(x0, a, b_prev):
    """b_i = a * x0_i + (1 - a) * b_{i-1}; returns b (same length) and the b before each row."""
    b = np.empty(len(x0)); before = np.empty(len(x0)); s = b_prev
    for i, x in enumerate(x0):
        before[i] = s; s = a * x + (1 - a) * s; b[i] = s
    return b, before


class EWMPool:
    """Inner model of the smoothed-anchor targets: the residual e = y - b is forecast by the empirical quantiles of its last
    POOL values (a conformal pool around the smoothed level), not by the last value. Same interface as CSPForecaster."""
    POOL = 1000
    def __init__(self, alpha): self.alpha = alpha; self.e = np.empty(0)
    def fit(self, X, y): self.e = np.asarray(y, float)[-self.POOL:]; return self
    def predict(self, X):
        X = np.asarray(X, float); n = len(X); lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        rq = RollingQuantile(self.e, self.POOL); qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5)
        for i in range(n):
            if i > 0: rq.push(X[i, 0])
            q = rq.quantiles(qs); lo[i], hi[i], pt[i] = q[0], q[1], q[2]
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas); lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        rq = RollingQuantile(self.e, self.POOL)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        for i in range(n):
            if i > 0: rq.push(X[i, 0])
            q = rq.quantiles(qs); lo[:, i], hi[:, i], pt[i] = q[:K], q[K:2 * K], q[-1]
        return lo, hi, pt
    def update(self, X, y): self.e = np.append(self.e, np.asarray(y, float))[-self.POOL:]


class ARPool:
    """Adaptive conformal residual pool."""
    P = 8; POOL = 1000
    def __init__(self, alpha): self.alpha = alpha
    @staticmethod
    def _ridge(Z, t):
        A = np.column_stack([np.ones(len(Z)), Z]); G = A.T @ A
        return np.linalg.solve(G + 1e-3 * np.eye(A.shape[1]) * np.trace(G) / A.shape[1], A.T @ t)
    def _pt(self, X): X = np.asarray(X, float); return self.w[0] + X[:, :self.p] @ self.w[1:]
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); self.p = min(self.P, X.shape[1]); k = int(0.7 * len(y))
        if len(y) - k >= 10 and k > 3 * self.p:
            self.w = self._ridge(X[:k, :self.p], y[:k]); self.e = (y[k:] - self._pt(X[k:]))[-self.POOL:]
        else:
            self.w = self._ridge(X[:, :self.p], y); self.e = y - self._pt(X)
        self.w = self._ridge(X[:, :self.p], y); return self
    def predict(self, X):
        X = np.asarray(X, float); pt = self._pt(X); n = len(X); lo = np.empty(n); hi = np.empty(n)
        rq = RollingQuantile(self.e, self.POOL); qs = (self.alpha / 2, 1 - self.alpha / 2)
        for i in range(n):
            if i > 0: rq.push(X[i, 0] - pt[i - 1])
            ql, qh = rq.quantiles(qs); lo[i], hi[i] = pt[i] + ql, pt[i] + qh
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); pt = self._pt(X); n = len(X); K = len(alphas); lo = np.empty((K, n)); hi = np.empty((K, n))
        rq = RollingQuantile(self.e, self.POOL)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas])
        for i in range(n):
            if i > 0: rq.push(X[i, 0] - pt[i - 1])
            q = rq.quantiles(qs); lo[:, i], hi[:, i] = pt[i] + q[:K], pt[i] + q[K:]
        return lo, hi, pt
    def update(self, X, y): self.e = np.append(self.e, np.asarray(y, float) - self._pt(X))[-self.POOL:]


class ARVolPool(ARPool):
    """Adaptive conformal residual pool."""
    LAM = 0.1; SHORT_LAM = 0.25; SHORT_N = 450
    def fit(self, X, y):
        ARPool.fit(self, X, y)
        X = np.asarray(X, float); y = np.asarray(y, float)
        res = y - self._pt(X)
        floor = max(1e-12, 1e-10 * float(np.mean(np.abs(y))))
        s = max(float(np.mean(np.abs(res[:200]))), floor)
        self.lam_ = self.SHORT_LAM if len(y) < self.SHORT_N else self.LAM
        z = []
        for r in res:
            sc = s if s > floor else floor
            v = r / sc
            z.append(12.0 if v > 12.0 else (-12.0 if v < -12.0 else v))
            ar = abs(r); cap = 4.0 * sc
            s = self.lam_ * (cap if ar > cap else ar) + (1.0 - self.lam_) * s
        self.vst = [s, list(z[-self.POOL:]), floor]
        return self
    def _step_v(self, st, r):
        sc = st[0] if st[0] > st[2] else st[2]
        v = r / sc
        st[1].append(12.0 if v > 12.0 else (-12.0 if v < -12.0 else v))
        ar = abs(r); cap = 4.0 * sc
        st[0] = self.lam_ * (cap if ar > cap else ar) + (1.0 - self.lam_) * st[0]
    def predict(self, X):
        X = np.asarray(X, float); n = len(X); pt_all = self._pt(X)
        s, floor = self.vst[0], self.vst[2]; rq = RollingQuantile(self.vst[1], self.POOL)
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5); lam = self.lam_; oml = 1.0 - lam
        for i in range(n):
            sc = s if s > floor else floor
            ql, qh, qm = rq.quantiles(qs)
            p_i = pt_all[i]
            lo[i], hi[i], pt[i] = p_i + sc * ql, p_i + sc * qh, p_i + sc * qm
            if i + 1 < n:
                r = float(X[i + 1, 0]) - float(p_i); v = r / sc
                rq.push(12.0 if v > 12.0 else (-12.0 if v < -12.0 else v))
                ar = abs(r); cap = 4.0 * sc
                s = lam * (cap if ar > cap else ar) + oml * s
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas); pt_all = self._pt(X)
        s, floor = self.vst[0], self.vst[2]; rq = RollingQuantile(self.vst[1], self.POOL)
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        lam = self.lam_; oml = 1.0 - lam
        for i in range(n):
            sc = s if s > floor else floor
            q = rq.quantiles(qs); p_i = pt_all[i]
            lo[:, i], hi[:, i], pt[i] = p_i + sc * q[:K], p_i + sc * q[K:2 * K], p_i + sc * q[-1]
            if i + 1 < n:
                r = float(X[i + 1, 0]) - float(p_i); v = r / sc
                rq.push(12.0 if v > 12.0 else (-12.0 if v < -12.0 else v))
                ar = abs(r); cap = 4.0 * sc
                s = lam * (cap if ar > cap else ar) + oml * s
        return lo, hi, pt
    def update(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        res = y - self._pt(X)
        for r in res: self._step_v(self.vst, float(r))
        self.vst[1] = self.vst[1][-self.POOL:]


class ScaledPool:
    """Adaptive conformal residual pool."""
    LAM = 0.1; POOL = 1000
    SHORT_LAM = 0.3; SHORT_N = 300
    def __init__(self, alpha, a): self.alpha = alpha; self.a = a
    def _step(self, st, x_prev, y):
        anc = self.a * x_prev + (1 - self.a) * st[0]; r = y - anc
        sc = st[1] if st[1] > st[3] else st[3]
        v = r / sc
        z = 12.0 if v > 12.0 else (-12.0 if v < -12.0 else v)
        st[2].append(z); st[1] = self.LAM * abs(r) + (1 - self.LAM) * st[1]; st[0] = anc
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); d = np.abs(np.diff(y[:200])) if len(y) > 2 else np.ones(1)
        floor = max(1e-12, 1e-10 * float(np.mean(np.abs(y)))); s0 = max(float(np.mean(d)), floor)
        self.LAM = self.SHORT_LAM if len(y) < self.SHORT_N else ScaledPool.LAM
        self.st = [X[0, 0], s0, [], floor]
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]; return self
    def predict(self, X):
        X = np.asarray(X, float); n = len(X)
        anc_prev, s, floor = self.st[0], self.st[1], self.st[3]
        rq = RollingQuantile(self.st[2], self.POOL)
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5); a = self.a; oma = 1.0 - a; lam = self.LAM; oml = 1.0 - lam
        for i in range(n):
            xi = float(X[i, 0]); anc = a * xi + oma * anc_prev; sc = s if s > floor else floor
            ql, qh, qm = rq.quantiles(qs); lo[i], hi[i], pt[i] = anc + sc * ql, anc + sc * qh, anc + sc * qm
            if i + 1 < n:
                r = float(X[i + 1, 0]) - anc; v = r / sc
                rq.push(12.0 if v > 12.0 else (-12.0 if v < -12.0 else v))
                s = lam * abs(r) + oml * s; anc_prev = anc
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas)
        anc_prev, s, floor = self.st[0], self.st[1], self.st[3]
        rq = RollingQuantile(self.st[2], self.POOL)
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        a = self.a; oma = 1.0 - a; lam = self.LAM; oml = 1.0 - lam
        for i in range(n):
            xi = float(X[i, 0]); anc = a * xi + oma * anc_prev; sc = s if s > floor else floor
            q = rq.quantiles(qs); lo[:, i], hi[:, i], pt[i] = anc + sc * q[:K], anc + sc * q[K:2 * K], anc + sc * q[-1]
            if i + 1 < n:
                r = float(X[i + 1, 0]) - anc; v = r / sc
                rq.push(12.0 if v > 12.0 else (-12.0 if v < -12.0 else v))
                s = lam * abs(r) + oml * s; anc_prev = anc
        return lo, hi, pt
    def update(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]


class QRPool:
    """Adaptive conformal residual pool."""
    P = 4; POOL = 1000; IT = 15
    _h = (0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45)
    TAUS = np.array(_h + (0.5,) + tuple(1 - t for t in reversed(_h)))
    def __init__(self, alpha): self.alpha = alpha
    def _feat(self, X):
        X = np.asarray(X, float); p = self.p; D = (X[:, :p] - X[:, 1:p + 1]) / self.s
        mr = (X[:, 0] - X.mean(1)) / self.s
        return np.column_stack([np.ones(len(X)), D, np.abs(D[:, 0]), np.abs(D).mean(1), mr])
    def _fitq(self, A, t):
        if len(t) < 600:
            A = np.column_stack([A[:, :1], np.clip(A[:, 1:], -12.0, 12.0)]); t = np.clip(t, -12.0, 12.0)
        G0 = A.T @ A; lam = 1e-4 * np.trace(G0) / A.shape[1] * np.eye(A.shape[1]); W = np.empty((len(self.TAUS), A.shape[1]))
        w0 = np.linalg.solve(G0 + lam, A.T @ t)
        for k, tau in enumerate(self.TAUS):
            w = w0.copy()
            for _ in range(self.IT):
                r = t - A @ w; g = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), 1e-4)
                Ag = A * g[:, None]; w = np.linalg.solve(A.T @ Ag + lam * g.mean(), Ag.T @ t)
            W[k] = w
        return W
    def _grid(self, X): return np.sort(self._feat(X) @ self.W.T, axis=1)
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); self.p = min(self.P, X.shape[1] - 1)
        if self.p < 1 or len(y) < 60: raise ValueError("QRPool: too little data")
        t = y - X[:, 0]; s = float(np.mean(np.abs(t))); self.s = s if np.isfinite(s) and s > 0 else 1.0
        t = t / self.s; A = self._feat(X); k = int(0.7 * len(y))
        self.W = self._fitq(A[:k], t[:k]); self.Q = self._grid(X[k:])[-self.POOL:]; self.t = t[k:][-self.POOL:]
        self.W = self._fitq(A, t)
        if not (np.isfinite(self.W).all() and np.isfinite(self.Q).all()): raise ValueError("QRPool: non-finite fit")
        return self
    def _at(self, Q, a):
        Q = np.asarray(Q, float); T = self.TAUS
        def rd(x):
            if x <= T[0]: return Q[:, 0].copy()
            if x >= T[-1]: return Q[:, -1].copy()
            j = int(np.searchsorted(T, x, side="right")) - 1
            return (Q[:, j + 1] - Q[:, j]) / (T[j + 1] - T[j]) * (x - T[j]) + Q[:, j]
        return rd(a / 2), rd(1 - a / 2)
    def predict(self, X):
        X = np.asarray(X, float); n = len(X); a = float(self.alpha); G = self._grid(X); lo, hi = self._at(G, a)
        Q, t = self.Q, self.t; plo, phi = self._at(Q, a); sc = np.maximum(plo - t, t - phi)
        rq = RollingQuantile(sc, self.POOL)
        L = np.empty(n); U = np.empty(n)
        for i in range(n):
            if i > 0:
                ti = (X[i, 0] - X[i - 1, 0]) / self.s
                rq.push(max(float(lo[i - 1]) - ti, ti - float(hi[i - 1])))
            c = rq.quantile(min(1.0, (1 - a) * (1 + 1 / len(rq))))
            l, u = lo[i] - c, hi[i] + c
            if l > u: l = u = 0.5 * (l + u)
            L[i], U[i] = l, u
        pt = np.clip(G[:, len(self.TAUS) // 2], L, U)
        return PredictionInterval(lower=X[:, 0] + self.s * L, upper=X[:, 0] + self.s * U, point=X[:, 0] + self.s * pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas); G = self._grid(X)
        lo = np.empty((K, n)); hi = np.empty((K, n))
        tb = (X[1:, 0] - X[:-1, 0]) / self.s if n > 1 else np.empty(0)
        for k, a in enumerate(alphas):
            a = float(a); gl, gh = self._at(G, a); plo, phi = self._at(self.Q, a)
            sc = np.maximum(plo - self.t, self.t - phi)
            rq = RollingQuantile(sc, self.POOL)
            for i in range(n):
                if i > 0:
                    ti = float(tb[i - 1])
                    rq.push(max(float(gl[i - 1]) - ti, ti - float(gh[i - 1])))
                c = rq.quantile(min(1.0, (1 - a) * (1 + 1 / len(rq))))
                l, u = gl[i] - c, gh[i] + c
                if l > u: l = u = 0.5 * (l + u)
                lo[k, i], hi[k, i] = l, u
        pt = np.clip(G[:, len(self.TAUS) // 2], lo[0], hi[0])
        return X[:, 0] + self.s * lo, X[:, 0] + self.s * hi, X[:, 0] + self.s * pt
    def update(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        self.Q = np.vstack([self.Q, self._grid(X)])[-self.POOL:]; self.t = np.append(self.t, (y - X[:, 0]) / self.s)[-self.POOL:]


class QRPool8(QRPool):
    P = 8


class GBQPool(QRPool):
    """Adaptive conformal residual pool."""
    P = 16; GB_IT = 280
    _h = (0.01, 0.025, 0.05, 0.1, 0.25)
    TAUS = np.array(_h + (0.5,) + tuple(1 - t for t in reversed(_h)))
    def _fitq(self, A, t):
        return fit_gbq_quantiles(A[:, 1:], t, self.TAUS, self.GB_IT, 15)
    def _grid(self, X):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            from contextlib import nullcontext as threadpool_limits
        F = np.ascontiguousarray(self._feat(X)[:, 1:], dtype=np.float64)
        with threadpool_limits(limits=1):
            return np.sort(np.column_stack([m.predict(F) for m in self.W]), axis=1)
    def _clone_for_eval(self):
        c = object.__new__(type(self))
        c.alpha = self.alpha; c.p = self.p; c.s = self.s
        c.W = self.W; c.Q = self.Q.copy(); c.t = self.t.copy()
        return c
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); self.p = min(self.P, X.shape[1] - 1)
        if self.p < 1 or len(y) < 300: raise ValueError("GBQPool: too little data")
        t = y - X[:, 0]; s = float(np.mean(np.abs(t))); self.s = s if np.isfinite(s) and s > 0 else 1.0
        t = t / self.s; A = self._feat(X); k = int(0.7 * len(y))
        self.W = self._fitq(A[:k], t[:k]); self.Q = self._grid(X[k:])[-self.POOL:]; self.t = t[k:][-self.POOL:]
        self.W = self._fitq(A, t)
        if not np.isfinite(self.Q).all(): raise ValueError("GBQPool: non-finite fit")
        return self
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas); G = self._grid(X); lo = np.empty((K, n)); hi = np.empty((K, n))
        tb = (X[1:, 0] - X[:-1, 0]) / self.s if n > 1 else np.empty(0)
        for k, a in enumerate(alphas):
            a = float(a); gl, gh = self._at(G, a); plo, phi = self._at(self.Q, a)
            sc = np.maximum(plo - self.t, self.t - phi)
            rq = RollingQuantile(sc, self.POOL)
            for i in range(n):
                if i > 0:
                    ti = float(tb[i - 1])
                    rq.push(max(float(gl[i - 1]) - ti, ti - float(gh[i - 1])))
                c = rq.quantile(min(1.0, (1 - a) * (1 + 1 / len(rq))))
                l, u = gl[i] - c, gh[i] + c
                if l > u: l = u = 0.5 * (l + u)
                lo[k, i], hi[k, i] = l, u
        return X[:, 0] + self.s * lo, X[:, 0] + self.s * hi, X[:, 0] + self.s * G[:, len(self.TAUS) // 2]


GB_ON = True; GB_MIN_COLS = 12; GB_MIN_ROWS = 500
GB_SEASONS = (1, 1440, 288, 48, 24, 7)
QR8_ON = True


class CondPool(ScaledPool):
    """Adaptive conformal residual pool."""
    SHK = 15; MINQ = 10; MINC = 100
    def _step(self, st, x_prev, y):
        sg = st[5]; ScaledPool._step(self, st, x_prev, y); st[4].append(sg)
        r = st[2][-1]; st[5] = 0 if r == 0 else (1 if r > 0 else -1) * (2 if abs(r) > 1.0 else 1)
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); d = np.abs(np.diff(y[:200])) if len(y) > 2 else np.ones(1)
        floor = max(1e-12, 1e-10 * float(np.mean(np.abs(y)))); s0 = max(float(np.mean(d)), floor)
        self.LAM = self.SHORT_LAM if len(y) < self.SHORT_N else ScaledPool.LAM
        self.st = [X[0, 0], s0, [], floor, [], 0]
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]; self.st[4] = self.st[4][-self.POOL:]; return self
    def predict(self, X):
        X = np.asarray(X, float); n = len(X)
        anc_prev, s, floor, cur_g = self.st[0], self.st[1], self.st[3], self.st[5]
        rq = RegimeRollingQuantile(self.st[2], self.st[4], self.POOL)
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5); a = self.a; oma = 1.0 - a; lam = self.LAM; oml = 1.0 - lam
        for i in range(n):
            xi = float(X[i, 0]); anc = a * xi + oma * anc_prev; sc = s if s > floor else floor
            ql, qh, qm = rq.shrunk_quantiles(cur_g, qs, self.MINQ)
            lo[i], hi[i], pt[i] = anc + sc * ql, anc + sc * qh, anc + sc * qm
            if i + 1 < n:
                sg = cur_g; r = float(X[i + 1, 0]) - anc; v = r / sc
                zv = 12.0 if v > 12.0 else (-12.0 if v < -12.0 else v)
                rq.push(zv, sg)
                s = lam * abs(r) + oml * s; anc_prev = anc
                cur_g = 0 if zv == 0 else (1 if zv > 0 else -1) * (2 if abs(zv) > 1.0 else 1)
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas)
        anc_prev, s, floor, cur_g = self.st[0], self.st[1], self.st[3], self.st[5]
        rq = RegimeRollingQuantile(self.st[2], self.st[4], self.POOL)
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        a = self.a; oma = 1.0 - a; lam = self.LAM; oml = 1.0 - lam
        for i in range(n):
            xi = float(X[i, 0]); anc = a * xi + oma * anc_prev; sc = s if s > floor else floor
            q = rq.shrunk_quantiles(cur_g, qs, self.MINQ)
            lo[:, i], hi[:, i], pt[i] = anc + sc * q[:K], anc + sc * q[K:2 * K], anc + sc * q[-1]
            if i + 1 < n:
                sg = cur_g; r = float(X[i + 1, 0]) - anc; v = r / sc
                zv = 12.0 if v > 12.0 else (-12.0 if v < -12.0 else v)
                rq.push(zv, sg)
                s = lam * abs(r) + oml * s; anc_prev = anc
                cur_g = 0 if zv == 0 else (1 if zv > 0 else -1) * (2 if abs(zv) > 1.0 else 1)
        return lo, hi, pt
    def update(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]; self.st[4] = self.st[4][-self.POOL:]


class LevPool(ScaledPool):
    """Adaptive conformal residual pool."""
    SHK = 15; MINQ = 10; MINC = 100
    _CAP_VOL = False
    def _step(self, st, x_prev, y):
        sg = st[5]; ScaledPool._step(self, st, x_prev, y); st[4].append(sg)
        r = st[2][-1]; st[6] = 0.02 * y + (1 - 0.02) * st[6]
        st[5] = (0 if r == 0 else (1 if r > 0 else -1) * (2 if abs(r) > 1.0 else 1)) * 10 + (1 if y > st[6] else -1)
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); d = np.abs(np.diff(y[:200])) if len(y) > 2 else np.ones(1)
        floor = max(1e-12, 1e-10 * float(np.mean(np.abs(y)))); s0 = max(float(np.mean(d)), floor)
        self.LAM = self.SHORT_LAM if len(y) < self.SHORT_N else ScaledPool.LAM
        self.st = [X[0, 0], s0, [], floor, [], 0, X[0, 0]]
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]; self.st[4] = self.st[4][-self.POOL:]; return self
    def predict(self, X):
        X = np.asarray(X, float); n = len(X)
        anc_prev, s, floor, cur_g, lev = self.st[0], self.st[1], self.st[3], self.st[5], self.st[6]
        rq = RegimeRollingQuantile(self.st[2], self.st[4], self.POOL)
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5); a = self.a; oma = 1.0 - a; lam = self.LAM; oml = 1.0 - lam
        cap_vol = self._CAP_VOL
        for i in range(n):
            xi = float(X[i, 0]); anc = a * xi + oma * anc_prev; sc = s if s > floor else floor
            ql, qh, qm = rq.shrunk_quantiles(cur_g, qs, self.MINQ)
            lo[i], hi[i], pt[i] = anc + sc * ql, anc + sc * qh, anc + sc * qm
            if i + 1 < n:
                sg = cur_g; y_next = float(X[i + 1, 0]); r = y_next - anc; v = r / sc
                zv = 12.0 if v > 12.0 else (-12.0 if v < -12.0 else v)
                rq.push(zv, sg)
                ar = abs(r)
                if cap_vol:
                    cap = 4.0 * sc
                    if ar > cap: ar = cap
                s = lam * ar + oml * s; anc_prev = anc
                lev = 0.02 * y_next + 0.98 * lev
                cur_g = (0 if zv == 0 else (1 if zv > 0 else -1) * (2 if abs(zv) > 1.0 else 1)) * 10 + (1 if y_next > lev else -1)
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas)
        anc_prev, s, floor, cur_g, lev = self.st[0], self.st[1], self.st[3], self.st[5], self.st[6]
        rq = RegimeRollingQuantile(self.st[2], self.st[4], self.POOL)
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        a = self.a; oma = 1.0 - a; lam = self.LAM; oml = 1.0 - lam
        cap_vol = self._CAP_VOL
        for i in range(n):
            xi = float(X[i, 0]); anc = a * xi + oma * anc_prev; sc = s if s > floor else floor
            q = rq.shrunk_quantiles(cur_g, qs, self.MINQ)
            lo[:, i], hi[:, i], pt[i] = anc + sc * q[:K], anc + sc * q[K:2 * K], anc + sc * q[-1]
            if i + 1 < n:
                sg = cur_g; y_next = float(X[i + 1, 0]); r = y_next - anc; v = r / sc
                zv = 12.0 if v > 12.0 else (-12.0 if v < -12.0 else v)
                rq.push(zv, sg)
                ar = abs(r)
                if cap_vol:
                    cap = 4.0 * sc
                    if ar > cap: ar = cap
                s = lam * ar + oml * s; anc_prev = anc
                lev = 0.02 * y_next + 0.98 * lev
                cur_g = (0 if zv == 0 else (1 if zv > 0 else -1) * (2 if abs(zv) > 1.0 else 1)) * 10 + (1 if y_next > lev else -1)
        return lo, hi, pt
    def update(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]; self.st[4] = self.st[4][-self.POOL:]


class RobLevPool(LevPool):
    """Adaptive conformal residual pool."""
    _CAP_VOL = True
    def _step(self, st, x_prev, y):
        sg = st[5]
        anc = self.a * x_prev + (1.0 - self.a) * st[0]; r = y - anc
        sc = st[1] if st[1] > st[3] else st[3]
        v = r / sc
        z = 12.0 if v > 12.0 else (-12.0 if v < -12.0 else v)
        st[2].append(z)
        ar = abs(r); cap = 4.0 * sc
        if ar > cap: ar = cap
        st[1] = self.LAM * ar + (1.0 - self.LAM) * st[1]; st[0] = anc
        st[4].append(sg); st[6] = 0.02 * y + 0.98 * st[6]
        st[5] = (0 if z == 0 else (1 if z > 0 else -1) * (2 if abs(z) > 1.0 else 1)) * 10 + (1 if y > st[6] else -1)


RB_A = (1.0, 0.15)


class PatternKNNPool(ScaledPool):
    """Adaptive conformal residual pool."""
    W = 6; K = 40; SHK = 25
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        if len(y) < 40: raise ValueError("PatternKNNPool needs >=40 points")
        hist = np.concatenate([[float(X[0, 0])], y]); d = np.diff(hist)
        floor = max(1e-12, 1e-10 * float(np.mean(np.abs(y))))
        s = max(float(np.mean(np.abs(d[:200]))), floor)
        self.LAM = self.SHORT_LAM if len(y) < self.SHORT_N else ScaledPool.LAM
        z = np.empty(len(d), dtype=np.float64)
        for i in range(len(d)):
            r = d[i]; sc = s if s > floor else floor; v = r / sc
            z[i] = 50.0 if v > 50.0 else (-50.0 if v < -50.0 else v)
            ar = abs(r); cap = 4.0 * sc
            s = self.LAM * (cap if ar > cap else ar) + (1.0 - self.LAM) * s
        self.st = [float(hist[-1]), s, list(z[-self.POOL:]), floor]
        return self
    def _q_knn_fast(self, z_view, rq, wts, qs):
        qa = rq.quantiles(qs)
        n = len(z_view); w = self.W
        if n < w + 25: return qa
        M = n - w
        wins = np.lib.stride_tricks.sliding_window_view(z_view[:-1], w)
        targets = z_view[w:]; cur = z_view[-w:]
        dists = np.abs(wins - cur) @ wts
        k = min(self.K, M); idx = np.argpartition(dists, k - 1)[:k]
        zk = targets[idx]; dk = dists[idx]
        med_d = float(np.median(dk))
        if med_d > 1e-9:
            wk = np.exp(-dk / med_d); ord_ = np.argsort(zk); zs = zk[ord_]; ws = wk[ord_]
            cdf = np.cumsum(ws); cdf = (cdf - 0.5 * ws) / cdf[-1]
            q_knn = np.interp(qs, cdf, zs)
        else:
            q_knn = _lerp_sorted(sorted(zk.tolist()), qs)
        wt = k / (k + self.SHK)
        return wt * q_knn + (1.0 - wt) * qa
    def _step_k(self, st, y_val):
        r = y_val - st[0]; sc = st[1] if st[1] > st[3] else st[3]
        v = r / sc; zv = 50.0 if v > 50.0 else (-50.0 if v < -50.0 else v)
        st[2].append(zv); ar = abs(r); cap = 4.0 * sc
        st[1] = self.LAM * (cap if ar > cap else ar) + (1.0 - self.LAM) * st[1]
        st[0] = float(y_val)
    def predict(self, X):
        X = np.asarray(X, float); n = len(X)
        last_y, s, floor = self.st[0], self.st[1], self.st[3]
        init_z = self.st[2][-self.POOL:]; n0 = len(init_z)
        z_buf = np.empty(n0 + n, dtype=np.float64); z_buf[:n0] = init_z; cur_len = n0
        rq = RollingQuantile(init_z, self.POOL); wts = np.linspace(0.6, 1.4, self.W)
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5); lam = self.LAM; oml = 1.0 - lam
        for i in range(n):
            anc = float(X[i, 0]); sc = s if s > floor else floor
            z_view = z_buf[max(0, cur_len - self.POOL):cur_len]
            ql, qh, qm = self._q_knn_fast(z_view, rq, wts, qs)
            lo[i], hi[i], pt[i] = anc + sc * ql, anc + sc * qh, anc + sc * qm
            if i + 1 < n:
                y_val = float(X[i + 1, 0]); r = y_val - last_y; v = r / sc
                zv = 50.0 if v > 50.0 else (-50.0 if v < -50.0 else v)
                z_buf[cur_len] = zv; cur_len += 1; rq.push(zv)
                ar = abs(r); cap = 4.0 * sc
                s = lam * (cap if ar > cap else ar) + oml * s; last_y = y_val
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas)
        last_y, s, floor = self.st[0], self.st[1], self.st[3]
        init_z = self.st[2][-self.POOL:]; n0 = len(init_z)
        z_buf = np.empty(n0 + n, dtype=np.float64); z_buf[:n0] = init_z; cur_len = n0
        rq = RollingQuantile(init_z, self.POOL); wts = np.linspace(0.6, 1.4, self.W)
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        lam = self.LAM; oml = 1.0 - lam
        for i in range(n):
            anc = float(X[i, 0]); sc = s if s > floor else floor
            z_view = z_buf[max(0, cur_len - self.POOL):cur_len]
            q = self._q_knn_fast(z_view, rq, wts, qs)
            lo[:, i], hi[:, i], pt[i] = anc + sc * q[:K], anc + sc * q[K:2 * K], anc + sc * q[-1]
            if i + 1 < n:
                y_val = float(X[i + 1, 0]); r = y_val - last_y; v = r / sc
                zv = 50.0 if v > 50.0 else (-50.0 if v < -50.0 else v)
                z_buf[cur_len] = zv; cur_len += 1; rq.push(zv)
                ar = abs(r); cap = 4.0 * sc
                s = lam * (cap if ar > cap else ar) + oml * s; last_y = y_val
        return lo, hi, pt
    def update(self, X, y):
        for val in np.asarray(y, float).ravel(): self._step_k(self.st, float(val))
        self.st[2] = self.st[2][-self.POOL:]


PKNN_ON = True


class LogHoltRobPool(ScaledPool):
    """Adaptive conformal residual pool."""
    def __init__(self, alpha, a=0.35, b=0.15, phi=0.85):
        ScaledPool.__init__(self, alpha, a); self.b = b; self.phi = phi
    def _step_lh(self, st, ly):
        anc = st[0] + self.phi * st[1]
        r = ly - anc; sc = st[2] if st[2] > st[4] else st[4]
        v = r / sc; zv = 50.0 if v > 50.0 else (-50.0 if v < -50.0 else v)
        st[3].append(zv)
        ar = abs(r); cap = 4.0 * sc
        st[2] = self.LAM * (cap if ar > cap else ar) + (1.0 - self.LAM) * st[2]
        nl = self.a * ly + (1.0 - self.a) * anc
        st[1] = self.b * (nl - st[0]) + (1.0 - self.b) * self.phi * st[1]
        st[0] = nl
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float)
        if len(y) < 20 or np.min(y) <= 0 or np.min(X[:, 0]) <= 0:
            raise ValueError("LogHoltRobPool requires strictly positive series (n>=20)")
        self._eps = 1e-9 * float(np.mean(y))
        ly = np.log(np.maximum(y, self._eps)); lx0 = float(np.log(max(float(X[0, 0]), self._eps)))
        d = np.abs(np.diff(ly[:200])) if len(ly) > 2 else np.ones(1)
        floor = 1e-8; s0 = max(float(np.mean(d)), floor)
        self.LAM = self.SHORT_LAM if len(y) < self.SHORT_N else ScaledPool.LAM
        b0 = float(np.median(np.diff(ly[:min(8, len(ly))]))) if len(ly) > 2 else 0.0
        self.st = [lx0, b0, s0, [], floor]
        for i in range(len(ly)): self._step_lh(self.st, float(ly[i]))
        self.st[3] = self.st[3][-self.POOL:]; return self
    def _safe_exp(self, v): return np.exp(np.clip(v, -50.0, 50.0))
    def predict(self, X):
        X = np.asarray(X, float); n = len(X)
        l_st, b_st, s, floor = self.st[0], self.st[1], self.st[2], self.st[4]
        rq = RollingQuantile(self.st[3], self.POOL)
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        qs = (self.alpha / 2, 1 - self.alpha / 2, 0.5)
        a = self.a; oma = 1.0 - a; b_p = self.b; omb = 1.0 - b_p; phi = self.phi; lam = self.LAM; oml = 1.0 - lam; eps = self._eps
        for i in range(n):
            anc = l_st + phi * b_st; sc = s if s > floor else floor
            ql, qh, qm = rq.quantiles(qs)
            lo[i], hi[i], pt[i] = anc + sc * ql, anc + sc * qh, anc + sc * qm
            if i + 1 < n:
                ly = float(np.log(max(float(X[i + 1, 0]), eps)))
                r = ly - anc; v = r / sc
                rq.push(50.0 if v > 50.0 else (-50.0 if v < -50.0 else v))
                ar = abs(r); cap = 4.0 * sc
                s = lam * (cap if ar > cap else ar) + oml * s
                nl = a * ly + oma * anc
                b_st = b_p * (nl - l_st) + omb * phi * b_st
                l_st = nl
        return PredictionInterval(lower=self._safe_exp(lo), upper=self._safe_exp(hi), point=self._safe_exp(pt))
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas)
        l_st, b_st, s, floor = self.st[0], self.st[1], self.st[2], self.st[4]
        rq = RollingQuantile(self.st[3], self.POOL)
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n)
        qs = tuple([a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5])
        a = self.a; oma = 1.0 - a; b_p = self.b; omb = 1.0 - b_p; phi = self.phi; lam = self.LAM; oml = 1.0 - lam; eps = self._eps
        for i in range(n):
            anc = l_st + phi * b_st; sc = s if s > floor else floor
            q = rq.quantiles(qs)
            lo[:, i], hi[:, i], pt[i] = anc + sc * q[:K], anc + sc * q[K:2 * K], anc + sc * q[-1]
            if i + 1 < n:
                ly = float(np.log(max(float(X[i + 1, 0]), eps)))
                r = ly - anc; v = r / sc
                rq.push(50.0 if v > 50.0 else (-50.0 if v < -50.0 else v))
                ar = abs(r); cap = 4.0 * sc
                s = lam * (cap if ar > cap else ar) + oml * s
                nl = a * ly + oma * anc
                b_st = b_p * (nl - l_st) + omb * phi * b_st
                l_st = nl
        return self._safe_exp(lo), self._safe_exp(hi), self._safe_exp(pt)
    def update(self, X, y):
        for val in np.asarray(y, float).ravel():
            self._step_lh(self.st, float(np.log(max(float(val), self._eps))))
        self.st[3] = self.st[3][-self.POOL:]


LH_ON = True
KL_A = (1.0, 0.15,)
KC_A = (1.0, 0.5, 0.15, 0.05,)


def _raw(mode): return mode in ("ar", "ar_v", "qr", "qr8", "gbq") or mode.startswith("sc") or mode.startswith("kc") or mode.startswith("kl") or mode.startswith("rb") or mode == "lh" or mode in ("pknn", "pknn4", "pknn2")


def _clone_val_model(mdl):
    if hasattr(mdl, "_clone_for_eval"):
        return mdl._clone_for_eval()
    return copy.deepcopy(mdl)


class CSPUltraEngine(CSPAutoACF):
    _mk_mode = "level"
    def _make(self, season, alpha):
        if self._mk_mode.startswith("ewm"): return EWMPool(alpha)
        if self._mk_mode == "ar": return ARPool(alpha)
        if self._mk_mode == "ar_v": return ARVolPool(alpha)
        if self._mk_mode == "qr": return QRPool(alpha)
        if self._mk_mode == "qr8": return QRPool8(alpha)
        if self._mk_mode == "gbq": return GBQPool(alpha)
        if self._mk_mode.startswith("sc"): return ScaledPool(alpha, float(self._mk_mode[2:]))
        if self._mk_mode.startswith("kc"): return CondPool(alpha, float(self._mk_mode[2:]))
        if self._mk_mode.startswith("kl"): return LevPool(alpha, float(self._mk_mode[2:]))
        if self._mk_mode.startswith("rb"): return RobLevPool(alpha, float(self._mk_mode[2:]))
        if self._mk_mode == "lh": return LogHoltRobPool(alpha)
        if self._mk_mode == "pknn": return PatternKNNPool(alpha, 1.0)
        if self._mk_mode == "pknn4": p4 = PatternKNNPool(alpha, 1.0); p4.W = 4; p4.K = 30; return p4
        if self._mk_mode == "pknn2": p2 = PatternKNNPool(alpha, 1.0); p2.W = 2; p2.K = 35; p2.SHK = 12; return p2
        return CSPAutoACF._make(self, season, alpha)
    def _score(self, mode, season, X, y, v):
        Xt, yt, bt = self._target(mode, X, y); n = len(yt); a0 = n - v
        self._mk_mode = mode
        try: mdl = self._make(season, VAL_ALPHAS[0])
        finally: self._mk_mode = "level"
        mdl.fit(Xt[:a0], yt[:a0])
        cache = getattr(self, "_val_cache", None)
        if cache is not None:
            cache[(mode, season, v)] = (_clone_val_model(mdl), Xt, yt, bt)
        if FAST_SCORE and hasattr(mdl, "predict_multi"):
            col0 = self.lag1_col if mode in ("level", "diff") else 0
            if v <= 1 or np.array_equal(Xt[a0 + 1 : a0 + v, col0], yt[a0 : a0 + v - 1]):
                lo, hi, pt = mdl.predict_multi(Xt[a0 : a0 + v], VAL_ALPHAS)
            else:
                K = len(VAL_ALPHAS); lo = np.empty((K, v)); hi = np.empty((K, v)); pt = np.empty(v)
                for s in range(0, v, self.val_batch):
                    e = min(s + self.val_batch, v); Xb, yb = Xt[a0 + s:a0 + e], yt[a0 + s:a0 + e]
                    lo[:, s:e], hi[:, s:e], pt[s:e] = mdl.predict_multi(Xb, VAL_ALPHAS); mdl.update(Xb, yb)
            b = bt[a0:]
            return _wis(y[a0:], lo + b, hi + b, pt + b, VAL_ALPHAS)
        models = [copy.deepcopy(mdl) for _ in VAL_ALPHAS]
        for k, a in enumerate(VAL_ALPHAS): models[k].alpha = a
        lo = np.empty((len(VAL_ALPHAS), v)); hi = np.empty((len(VAL_ALPHAS), v)); pt = np.empty(v)
        for s in range(0, v, self.val_batch):
            e = min(s + self.val_batch, v); Xb, yb = Xt[a0 + s:a0 + e], yt[a0 + s:a0 + e]
            for k, m_i in enumerate(models):
                pi = m_i.predict(Xb); lo[k, s:e], hi[k, s:e] = pi.lower, pi.upper
                if k == 0: pt[s:e] = pi.point
            for m_i in models: m_i.update(Xb, yb)
        b = bt[a0:]
        return _wis(y[a0:], lo + b, hi + b, pt + b, VAL_ALPHAS)

    def _target(self, mode, X, y):
        if mode in ("level", "diff"):
            return CSPAutoACF._target(mode, X, y)
        if _raw(mode):
            return np.asarray(X, float), np.asarray(y, float), np.zeros(len(y))
        a = float(mode[3:]); X = np.asarray(X, float); x0 = X[:, self.lag1_col]
        b, before = _ewm_base(x0, a, x0[0])
        e_prev = x0 - before
        return np.column_stack([e_prev, np.zeros(len(X))]), np.asarray(y, float) - b, b

    def _modes(self, X):
        return ["level"] + (["diff"] if X.shape[1] >= 2 else []) + [f"ewm{a}" for a in EWM_A] + ((["ar", "ar_v"] if len(X) < 500 else ["ar"]) if AR_ON and X.shape[1] >= 2 else []) + (["qr"] if QR_ON and X.shape[1] >= 3 else []) + (["qr8"] if QR_ON and QR8_ON and X.shape[1] >= 9 else []) + (["gbq"] if GB_ON and X.shape[1] >= GB_MIN_COLS and len(X) >= GB_MIN_ROWS and not isinstance(self.seasonal_period, str) and int(self.seasonal_period) in GB_SEASONS else []) + [f"sc{a}" for a in SC_A] + [f"kc{a}" for a in KC_A] + [f"kl{a}" for a in KL_A] + [f"rb{a}" for a in RB_A] + (["lh"] if LH_ON and getattr(self, "_pos", True) else []) + ((["pknn", "pknn4", "pknn2"] if len(X) < 500 else ["pknn", "pknn4"]) if PKNN_ON else [])

    def fit(self, X_train, y_train):
        X = np.asarray(X_train, float); X = X.reshape(-1, 1) if X.ndim == 1 else X; y = np.asarray(y_train, float).ravel()
        self._ytr = y; h = len(y); self._nonneg = bool(h >= 20 and np.all(y >= 0.0)); self._pos = bool(h >= 20 and np.min(y) > 0.0 and np.min(X[:, 0]) > 0.0)
        forced = getattr(self, "_force", None); proto = None
        if COMB_ON and forced is None:
            self.__dict__.pop("mate_", None); self.__dict__.pop("_last", None); proto = copy.deepcopy(self)
        m = int(X.shape[1]) if isinstance(self.seasonal_period, str) and X.shape[1] >= 2 else (1 if isinstance(self.seasonal_period, str) else int(self.seasonal_period))
        v = int(min(self.val_max, h // 5)); scores = {}
        own_cache = forced is None
        if own_cache:
            self._val_cache = {}
        try:
            if v >= 20 and forced is None:
                cands_base = self._candidates(m, h - v)
                for mode in self._modes(X):
                    for c in ([1] if mode.startswith("ewm") or _raw(mode) else cands_base):
                        try: scores[(mode, c)] = self._score(mode, c, X, y, v)
                        except Exception: scores[(mode, c)] = np.inf
            elif h >= 18 and forced is None:
                acf1_s = float(np.corrcoef(y[:-1], y[1:])[0, 1]) if np.std(y[:-1]) > 0 and np.std(y[1:]) > 0 else 0.0
                if np.isfinite(acf1_s) and acf1_s >= 0.65:
                    v = max(6, min(h // 3, 20))
                    old_vb = self.val_batch; self.val_batch = 1
                    try:
                        cands_short = self._candidates(m, h - v)
                        short_modes = ["level"] + (["diff"] if X.shape[1] >= 2 else []) + ["ewm0.5", "ewm0.15", "sc1.0", "sc0.5", "sc0.15", "rb1.0", "rb0.15"] + (["lh"] if self._pos else []) + ["pknn4", "pknn2", "kl1.0"]
                        for mode in short_modes:
                            for c in ([1] if mode.startswith("ewm") or _raw(mode) else cands_short):
                                try: scores[(mode, c)] = self._score(mode, c, X, y, v)
                                except Exception: scores[(mode, c)] = np.inf
                        if ("level", m) not in scores and h - v >= m + 4:
                            try: scores[("level", m)] = self._score("level", m, X, y, v)
                            except Exception: pass
                    finally:
                        self.val_batch = old_vb
                    def_sc = scores.get(("level", m), scores.get(("level", 1), np.inf))
                    if np.isfinite(def_sc):
                        for k_s in list(scores.keys()):
                            if k_s != ("level", m) and scores[k_s] > 0.78 * def_sc:
                                scores[k_s] = np.inf
                    else:
                        scores.clear()
            if ("ar", 1) in scores or ("qr", 1) in scores or ("qr8", 1) in scores or ("gbq", 1) in scores:
                d = np.diff(y[:h - v]); flat = float(np.mean(np.abs(d) <= 1e-9 * (np.abs(y).max() + 1e-12))) if len(d) else 1.0
                rest = [s for k, s in scores.items() if k[0] not in ("ar", "ar_v", "qr", "qr8", "gbq")]
                for g in ("ar", "qr", "qr8", "gbq"):
                    if (g, 1) in scores and (flat >= AR_MAX_FLAT or (rest and scores[(g, 1)] > AR_MARGIN * min(rest))): scores[(g, 1)] = np.inf
            if forced is not None:
                mode, season = forced
            elif scores and np.isfinite(min(scores.values())):
                mode, season = min(scores, key=lambda k: (scores[k], k[1], k[0] != "level"))
            else:
                mode, season = "level", m
            self.mode_ = mode
            self.choice_ = {"mode": mode, "season": int(season), "declared": int(m), "val_points": v,
                            "scores": {f"{k[0]}_{k[1]}": float(s) for k, s in scores.items()}}
            Xt, yt, bt = self._target(mode, X, y)
            self._mk_mode = mode; self.inner = self._make(season, self.alpha); self._mk_mode = "level"
            self.inner.fit(Xt, yt); self._is_fitted = True
            self._b_last = float(bt[-1]) if mode.startswith("ewm") else 0.0
            self.cal_ = {}; self._v = 0
            if CAL_ON and v >= 50 and (scores or forced is not None):
                try: self.cal_ = self._tail_cov(mode, season, X, y, v, (GRID_OUT if OUTER_CAL else ()) + GRID); self._v = v
                except Exception: self.cal_ = {}
            def _fam(md_):
                if md_ in ("level", "diff"): return "base"
                if md_.startswith("ewm"): return "ewm"
                if md_ in ("ar", "qr", "qr8", "gbq"): return "reg"
                if md_ in ("pknn", "pknn4", "pknn2"): return "knn"
                if md_ == "lh": return "lh"
                if md_.startswith("fg"): return "fin"
                return "vol"
            self.mate_ = None; self._mate_w = 0.5
            if proto is not None and np.isfinite(scores.get((mode, season), np.inf)):
                w_sc = scores[(mode, season)]; w_fam = _fam(mode)
                alt_div = [(sc, k[1], k) for k, sc in scores.items() if _fam(k[0]) != w_fam and np.isfinite(sc) and sc <= 1.04 * w_sc]
                alt_any = [(sc, k[1], k) for k, sc in scores.items() if k[0] != mode and np.isfinite(sc) and sc <= COMB_MARGIN * w_sc]
                pick = min(alt_div) if alt_div else (min(alt_any) if alt_any else None)
                if pick is not None:
                    try:
                        proto._force = pick[2]; proto._val_cache = self._val_cache
                        proto.fit(X_train, y_train); proto.__dict__.pop("_val_cache", None)
                        self.mate_ = proto
                        self.choice_["mate"] = f"{proto._force[0]}_{proto._force[1]}"
                        m_sc = pick[0]
                        self._mate_w = float(np.clip(w_sc / (w_sc + m_sc), 0.35, 0.5)) if (w_sc > 0 and m_sc > 0) else 0.5
                    except Exception: self.mate_ = None
        finally:
            if own_cache:
                self.__dict__.pop("_val_cache", None)
        return self

    def _ewm_rows(self, X):
        a = float(self.mode_[3:]); x0 = np.asarray(X, float)[:, self.lag1_col]
        b, before = _ewm_base(x0, a, self._b_last)
        return np.column_stack([x0 - before, np.zeros(len(x0))]), b

    def predict(self, X_test):
        a0 = self.alpha
        if ACI_ON: self.alpha = float(np.clip(a0 + getattr(self, "_aci", 0.0), a0 * ACI_LO, min(a0 * ACI_HI, 0.98)))
        try: pi = self._predict0(X_test)
        finally: self.alpha = a0
        mate = getattr(self, "mate_", None)
        if mate is not None:
            try:
                mate.alpha = a0; pm = mate.predict(X_test); L, U, P = (np.asarray(v, float) for v in (pi.lower, pi.upper, pi.point))
                l2, u2, p2 = (np.asarray(v, float) for v in (pm.lower, pm.upper, pm.point)); ok = np.isfinite(l2) & np.isfinite(u2) & np.isfinite(p2)
                mw = float(getattr(self, "_mate_w", 0.5)); pw0 = 1.0 - mw
                pi = PredictionInterval(lower=np.where(ok, pw0 * L + mw * l2, L), upper=np.where(ok, pw0 * U + mw * u2, U), point=np.where(ok, pw0 * P + mw * p2, P))
            except Exception: self.mate_ = None
        if getattr(self, "_nonneg", False): pi = PredictionInterval(lower=np.maximum(np.asarray(pi.lower, float), 0.0), upper=np.maximum(np.asarray(pi.upper, float), 0.0), point=np.maximum(np.asarray(pi.point, float), 0.0))
        self._last = (np.asarray(pi.lower, float), np.asarray(pi.upper, float)); return pi

    def update(self, X_new, y_new):
        last = getattr(self, "_last", None)
        if ACI_ON and last is not None:
            y = np.asarray(y_new, float).ravel(); lo, up = last
            if len(y) == len(lo):
                tol = 1e-9 * np.maximum(np.abs(lo) + np.abs(up), 1e-12); miss = ((y < lo - tol) | (y > up + tol)).astype(float); a = self.alpha
                self._aci = float(np.clip(getattr(self, "_aci", 0.0) + ACI_G * np.sum(a - miss), a * (ACI_LO - 1), a * (ACI_HI - 1)))
        if getattr(self, '_nonneg', False) and np.any(np.asarray(y_new, float) < 0.0): self._nonneg = False
        self._last = None
        mate = getattr(self, "mate_", None)
        if mate is not None:
            try: mate.update(X_new, y_new)
            except Exception: self.mate_ = None
        return self._update0(X_new, y_new)

    def _predict0(self, X_test):
        a0 = self.alpha; self.alpha = self._mapped(a0)
        try:
            if _raw(self.mode_):
                self.inner.alpha = self.alpha; X = np.asarray(X_test, float); return self.inner.predict(X.reshape(1, -1) if X.ndim == 1 else X)
            if not self.mode_.startswith("ewm"):
                return CSPAutoACF.predict(self, X_test)
            self.inner.alpha = self.alpha
            X = np.asarray(X_test, float); X = X.reshape(1, -1) if X.ndim == 1 else X
            Xt, b = self._ewm_rows(X); pi = self.inner.predict(Xt)
            return PredictionInterval(lower=np.asarray(pi.lower) + b, upper=np.asarray(pi.upper) + b, point=np.asarray(pi.point) + b)
        finally:
            self.alpha = a0

    def _update0(self, X_new, y_new):
        if _raw(self.mode_):
            X = np.asarray(X_new, float); return self.inner.update(X.reshape(1, -1) if X.ndim == 1 else X, y_new)
        if not self.mode_.startswith("ewm"):
            return CSPAutoACF.update(self, X_new, y_new)
        X = np.asarray(X_new, float); X = X.reshape(1, -1) if X.ndim == 1 else X; y = np.asarray(y_new, float).ravel()
        Xt, b = self._ewm_rows(X); self.inner.update(Xt, y - b); self._b_last = float(b[-1])

    def _tail_cov(self, mode, season, X, y, v, alphas):
        cache = getattr(self, "_val_cache", None)
        entry = cache.get((mode, season, v)) if cache is not None else None
        if entry is not None:
            cached_mdl, Xt, yt, bt = entry
            base = _clone_val_model(cached_mdl)
            base.alpha = alphas[0]
        else:
            Xt, yt, bt = self._target(mode, X, y)
            self._mk_mode = mode; base = self._make(season, alphas[0]); self._mk_mode = "level"; base.fit(Xt[:len(yt) - v], yt[:len(yt) - v])
        n = len(yt); a0 = n - v
        if FAST_SCORE and hasattr(base, "predict_multi"):
            col0 = self.lag1_col if mode in ("level", "diff") else 0
            if v <= 1 or np.array_equal(Xt[a0 + 1 : a0 + v, col0], yt[a0 : a0 + v - 1]):
                lo, hi, _ = base.predict_multi(Xt[a0 : a0 + v], alphas)
                hit = np.sum((yt[a0 : a0 + v] >= lo) & (yt[a0 : a0 + v] <= hi), axis=1)
            else:
                hit = np.zeros(len(alphas))
                for s in range(0, v, self.val_batch):
                    e = min(s + self.val_batch, v); Xb, yb = Xt[a0 + s:a0 + e], yt[a0 + s:a0 + e]
                    lo, hi, _ = base.predict_multi(Xb, alphas); hit += np.sum((yb >= lo) & (yb <= hi), axis=1); base.update(Xb, yb)
            return dict(zip(alphas, hit / v))
        models = [copy.deepcopy(base) for _ in alphas]
        for k, a in enumerate(alphas): models[k].alpha = a
        hit = np.zeros(len(alphas))
        for s in range(0, v, self.val_batch):
            e = min(s + self.val_batch, v); Xb, yb = Xt[a0 + s:a0 + e], yt[a0 + s:a0 + e]
            for k, mdl in enumerate(models):
                pi = mdl.predict(Xb); hit[k] += np.sum((yb >= np.asarray(pi.lower)) & (yb <= np.asarray(pi.upper)))
            for mdl in models: mdl.update(Xb, yb)
        return dict(zip(alphas, hit / v))

    def _mapped(self, alpha):
        r = self._mapped0(alpha)
        if not getattr(self, "cal_", None):
            return r
        for a in (0.02, 0.05, 0.10):
            if a < alpha - 1e-9:
                r = max(r, self._mapped0(a))
        return r

    def _mapped0(self, alpha):
        if not getattr(self, "cal_", None): return alpha
        need = (1 - alpha) + 0.5 * np.sqrt(alpha * (1 - alpha) / self._v)
        if alpha <= CAL_MIN_ALPHA + 1e-9:
            if not OUTER_CAL: return alpha
            if alpha >= 0.09:
                ok_n = [g for g, c in self.cal_.items() if alpha - 1e-9 <= g <= min(alpha + 0.08, 0.22) and c >= need]
                if ok_n and max(ok_n) > alpha + 1e-9:
                    return float(alpha + 0.55 * (max(ok_n) - alpha))
            elif alpha >= 0.045:
                ok_n = [g for g, c in self.cal_.items() if alpha - 1e-9 <= g <= alpha + MAX_SHIFT + 1e-9 and c >= need]
                if ok_n and max(ok_n) > alpha + 1e-9:
                    return float(max(ok_n))
            band = [g for g in sorted(self.cal_) if alpha / 2 - 1e-9 <= g <= alpha + 1e-9]
            if not band: return alpha
            ok = [g for g in band if self.cal_[g] >= need]
            return max(ok) if ok else min(band)
        ok = [g for g, c in self.cal_.items() if alpha - 1e-9 <= g <= alpha + MAX_SHIFT + 1e-9 and c >= need]
        return max(ok) if ok else alpha


# ---------------- Online Nearest-Analogue Expert (strictly causal, pure NumPy) ----------------
_AN_ON = True
_AN_K = 100
_AN_ETA = 0.1
_AN_PR = 2.0
_AN_MIN = 60
_AN_CAP = 5000
_AN_G0 = 2.0
_AN_CAPW = 1.0
_AN_G = np.array([0.0, 0.25, 0.5])
_AN_MEMO = {}


def _an_ew(x, lam):
    o = np.empty(len(x))
    s = float(np.mean(x[:20]))
    for i, v in enumerate(x.tolist()):
        s = lam * s + (1.0 - lam) * v
        o[i] = s
    return o


def _an_feats(y, m, n0):
    dy = np.diff(y, prepend=y[0])
    sc = np.mean(np.abs(dy[1:n0])) + 1e-12
    s = np.maximum(np.concatenate([[sc], _an_ew(np.abs(dy), 0.9)[:-1]]), 0.05 * sc)
    s2 = 0.5 * s + 0.5 * sc
    last = np.concatenate([[y[0]], y[:-1]])
    F = [np.concatenate([np.zeros(p), dy[:-p]]) / s2 for p in range(1, 7)]
    W = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3]
    for lam in (0.7, 0.9, 0.97):
        F.append((last - np.concatenate([[y[0]], _an_ew(y, lam)[:-1]])) / s2)
        W.append(0.5)
    F.append(np.log(s / sc))
    W.append(0.7)
    if m > 1 and n0 > 3 * m:
        e = (np.concatenate([np.zeros(m), y[:-m]]) - last) / s2
        e[:m] = 0.0
        F.append(e)
        W.append(0.5)
        if n0 > 4 * m:
            e2 = (np.concatenate([np.zeros(2 * m), y[:-2 * m]]) - last) / s2
            e2[: 2 * m] = 0.0
            F.append(e2)
            W.append(0.4)
        t = np.arange(len(y)) * 2.0 * np.pi / m
        F += [np.sin(t), np.cos(t)]
        W += [0.5, 0.5]
    return np.column_stack(F), np.array(W), dy / s2, s2


def _an_cases(y, last, m, n0):
    key = (len(y), n0, m, hash(y.tobytes()), last.tobytes())
    r = _AN_MEMO.get(key)
    if r is not None:
        return r
    e = len(y)
    yy = np.concatenate([y, last[1:], last[-1:]])
    X, W, zz, s2 = _an_feats(yy, m, n0)
    sd = np.std(X[10:n0], 0) + 1e-9
    iq = np.subtract(*np.percentile(X[10:n0], [75, 25], 0)) / 1.35
    sd = np.where(iq > 1e-6, np.minimum(sd, 3.0 * iq), sd)
    u = np.clip(X / sd, -8.0, 8.0) * W
    r = []
    c0 = u[10:e]
    for j in range(len(last)):
        dist = ((c0 - u[e + j]) ** 2).sum(1)
        K = int(min(max(30, min(_AN_K, len(c0) // 6)), len(c0) - 1))
        p = np.argpartition(dist, K)[:K]
        h = np.sqrt(dist[p].max()) + 1e-12
        w = np.maximum(1.0 - (np.sqrt(dist[p]) / h) ** 3, 0.02)
        z = zz[10 + p]
        o = np.argsort(z)
        w = w[o]
        cw = np.cumsum(w)
        r.append((float(last[j]), float(s2[e + j]), z[o], (cw - 0.5 * w) / cw[-1]))
    if len(_AN_MEMO) > 4:
        _AN_MEMO.clear()
    _AN_MEMO[key] = r
    return r


def _an_w(cum, k):
    p = -np.abs(_AN_G - 0.5) * _AN_PR
    if k:
        p = np.clip(p - _AN_ETA * (cum - cum.min()) / ((cum.min() + 1e-3 * cum[2]) / k + 1e-300), -50.0, 50.0)
    w = np.exp(p)
    return float((w * _AN_G).sum() / w.sum()) if k else 0.5


_an_fit0 = CSPUltraEngine.fit
_an_predict0 = CSPUltraEngine.predict
_an_update0 = CSPUltraEngine.update


def _an_fit(self, X_train, y_train):
    self._an = None
    r = _an_fit0(self, X_train, y_train)
    try:
        y = np.asarray(y_train, float).ravel()[-_AN_CAP:]
        if _AN_ON and getattr(self, "_force", None) is None and len(y) >= _AN_MIN and np.all(np.isfinite(y)):
            ch = getattr(self, "choice_", None) or {}
            m = int(ch.get("declared", getattr(self, "seasonal_period", 1)) or 1)
            self._an = dict(y=y.copy(), n0=len(y), m=m, cp=np.zeros(3), k=0, pend=None)
    except Exception:
        self._an = None
    return r


def _an_predict(self, X_test):
    pi = _an_predict0(self, X_test)
    st = getattr(self, "_an", None)
    if st is None:
        return pi
    try:
        st["pend"] = None
        L = np.asarray(pi.lower, float).ravel()
        U = np.asarray(pi.upper, float).ravel()
        P = np.asarray(pi.point, float).ravel()
        X = np.asarray(X_test, float)
        X = X.reshape(1, -1) if X.ndim == 1 else X
        last = X[:, self.lag1_col].astype(float)
        y = st["y"]
        if not (len(L) == len(P) == len(X)) or not np.all(np.isfinite(last)) or abs(last[0] - y[-1]) > 1e-9 * max(1.0, abs(y[-1])):
            return pi
        a = float(self.alpha)
        C = _an_cases(y, last, st["m"], st["n0"])
        q = np.array([[x0 + s * v for v in np.interp([a / 2.0, 1.0 - a / 2.0, 0.5], cw, z)] for x0, s, z, cw in C])
        if getattr(self, "_nonneg", False):
            q = np.maximum(q, 0.0)
        ok = np.isfinite(q).all(1) & np.isfinite(L) & np.isfinite(U) & np.isfinite(P)
        la = np.where(ok, q[:, 0], L)
        ua = np.where(ok, q[:, 1], U)
        pa = np.where(ok, q[:, 2], P)
        st["pend"] = (P.copy(), pa)
        wd = np.maximum(U - L, 0.0)
        c = _AN_CAPW * wd
        if st["k"] == 0:
            g0 = (ua - la) <= _AN_G0 * wd
            la = np.where(g0, la, L)
            ua = np.where(g0, ua, U)
        la = np.minimum(np.maximum(la, L - c), U + c)
        ua = np.maximum(np.minimum(ua, U + c), L - c)
        pa = np.clip(pa, L, U)
        wi = _an_w(st["cp"], st["k"])
        return PredictionInterval(
            lower=(L + wi * (la - L)).reshape(np.shape(pi.lower)),
            upper=(U + wi * (ua - U)).reshape(np.shape(pi.upper)),
            point=(P + wi * (pa - P)).reshape(np.shape(pi.point)),
        )
    except Exception:
        self._an = None
    return pi


def _an_update(self, X_new, y_new):
    st = getattr(self, "_an", None)
    if st is not None:
        try:
            yv = np.asarray(y_new, float).ravel()
            p = st["pend"]
            if not np.all(np.isfinite(yv)):
                self._an = None
            else:
                if p is not None and len(p[0]) == len(yv):
                    for i, g in enumerate(_AN_G):
                        st["cp"][i] += float(np.sum(np.abs(yv - (1.0 - g) * p[0] - g * p[1])))
                    st["k"] += len(yv)
                st["y"] = np.append(st["y"], yv)
                st["pend"] = None
        except Exception:
            self._an = None
    return _an_update0(self, X_new, y_new)


CSPUltraEngine.fit = _an_fit
CSPUltraEngine.predict = _an_predict
CSPUltraEngine.update = _an_update


# ---------------- Cycle-Aware Quantile-Forest Expert (optional scikit-learn) ----------------
_FO_ON = True
_FO_T = 80
_FO_LEAF = 5
_FO_MF = 0.5
_FO_MS = 0.6
_FO_MIN = 60
_FO_LV = 1.10
_FO_CY_MIN = 0.3
_FO_G = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
_FO_ETA = 0.4
_FO_PR = 2.0
_FO_MEMO = {}
_FO_FIT = {}


def _fo_x(yy, m, n0):
    X, _, zz, s2 = _an_feats(yy, m, n0)
    dy = np.diff(yy, prepend=yy[0])
    last = np.concatenate([[yy[0]], yy[:-1]])
    ex = (
        [np.abs(np.concatenate([np.zeros(p), dy[:-p]])) / s2 for p in (1, 2, 3)]
        + [(last - np.concatenate([np.full(p, yy[0]), last[:-p]])) / s2 for p in (6, 12, 24)]
        + [last / (np.mean(np.abs(yy[:n0])) + 1e-12)]
    )
    return np.column_stack([X] + ex), zz, s2


def _fo_cycles(yy, n0):
    h = np.diff(yy[:n0])
    n = len(h)
    mx = min(n // 5, 1500)
    if mx < 6 or not np.all(np.isfinite(h)):
        return []
    A = np.zeros(mx + 2)
    c_ = np.clip(h, *np.quantile(h, [0.01, 0.99]))
    for v in (c_, np.abs(c_)):
        v = v - v.mean()
        F = np.fft.rfft(v, 2 * n)
        c = np.fft.irfft(F * np.conj(F))[: mx + 2]
        if c[0] > 0:
            A = np.maximum(A, c / c[0] * n / (n - np.arange(mx + 2)))
    k = np.arange(4, mx + 1)
    pk = k[(A[k] >= A[k - 1]) & (A[k] >= A[k + 1]) & (A[k] >= max(0.1, 5.0 / np.sqrt(n)))]
    out = []
    if not len(pk) or A[pk].max() < _FO_CY_MIN:
        return []
    for p in pk[np.argsort(-A[pk], kind="stable")]:
        if all(min(p % q, q - p % q) > 2 and min(q % p, p - q % p) > 2 for q in out):
            out.append(int(p))
        if len(out) == 2:
            break
    return out


def _fo_cyc(yy, s2, P):
    dy = np.diff(yy, prepend=yy[0])
    lag = lambda p, v: np.concatenate([np.zeros(p), v[:-p]])
    C = []
    for p in P:
        a = [lag(p * q, dy) for q in (1, 2, 3)]
        C += [a[0] / s2, np.abs(a[0]) / s2, sum(a) / 3.0 / s2, sum(np.abs(x) for x in a) / 3.0 / s2]
    return np.column_stack(C)


def _fo_cases(y, last, m, n0):
    h0 = hash(y[:n0].tobytes())
    key = (len(y), n0, m, h0, hash(y.tobytes()), last.tobytes())
    r = _FO_MEMO.get(key)
    if r is not None:
        return r
    e = len(y)
    yy = np.concatenate([y, last[1:], last[-1:]])
    X, zz, s2 = _fo_x(yy, m, n0)
    s0 = 10
    M = _FO_FIT.get((n0, m, h0))
    P = _fo_cycles(yy, n0) if M is None else M._fo_P
    if P:
        X = np.column_stack([X, _fo_cyc(yy, s2, P)])
    if M is None:
        from sklearn.ensemble import RandomForestRegressor

        M = RandomForestRegressor(
            _FO_T, min_samples_leaf=_FO_LEAF, max_features=_FO_MF,
            random_state=0, n_jobs=1, max_samples=_FO_MS, bootstrap=True,
        )
        t = np.clip(zz[s0:n0], *np.quantile(zz[s0:n0], [0.005, 0.995]))
        M.fit(
            X[s0:n0],
            np.column_stack([t / (t.std() + 1e-12), np.abs(t) / (np.abs(t).std() + 1e-12)]) if P else t,
        )
        M._fo_P = P
        if len(_FO_FIT) > 2:
            _FO_FIT.clear()
        _FO_FIT[(n0, m, h0)] = M
    Lf = M.apply(X[s0 : e + len(last)])
    past = Lf[: e - s0]
    zp = zz[s0:e]
    r = []
    for j in range(len(last)):
        eq = past == Lf[e - s0 + j]
        w = (eq / eq.sum(0)).sum(1)
        k = w > 0
        z = zp[k]
        w = w[k]
        o = np.argsort(z)
        w = w[o]
        cw = np.cumsum(w)
        r.append((float(last[j]), float(s2[e + j]), z[o], (cw - 0.5 * w) / cw[-1]))
    if len(_FO_MEMO) > 4:
        _FO_MEMO.clear()
    _FO_MEMO[key] = r
    return r


def _fo_w(cum, k):
    if not k:
        return 0.75
    p = np.clip(-np.abs(_FO_G - 0.75) * _FO_PR - _FO_ETA * (cum - cum.min()) / ((cum.min() + 1e-3 * cum[3]) / k + 1e-300), -50.0, 50.0)
    w = np.exp(p)
    return float((w * _FO_G).sum() / w.sum())


_fo_fit0 = CSPUltraEngine.fit
_fo_predict0 = CSPUltraEngine.predict
_fo_update0 = CSPUltraEngine.update


def _fo_fit(self, X_train, y_train):
    self._fo = None
    r = _fo_fit0(self, X_train, y_train)
    try:
        y = np.asarray(y_train, float).ravel()[-_AN_CAP:]
        if _FO_ON and getattr(self, "_force", None) is None and len(y) >= _FO_MIN and np.all(np.isfinite(y)):
            import sklearn.ensemble  # noqa: F401
            ch = getattr(self, "choice_", None) or {}
            m = int(ch.get("declared", getattr(self, "seasonal_period", 1)) or 1)
            self._fo = dict(y=y.copy(), n0=len(y), m=m, cp=np.zeros(5), ci=np.zeros(5), k=0, pend=None)
    except Exception:
        self._fo = None
    return r


def _fo_predict(self, X_test):
    pi = _fo_predict0(self, X_test)
    st = getattr(self, "_fo", None)
    if st is None:
        return pi
    try:
        st["pend"] = None
        L = np.asarray(pi.lower, float).ravel()
        U = np.asarray(pi.upper, float).ravel()
        P = np.asarray(pi.point, float).ravel()
        X = np.asarray(X_test, float)
        X = X.reshape(1, -1) if X.ndim == 1 else X
        last = X[:, self.lag1_col].astype(float)
        y = st["y"]
        if not (len(L) == len(P) == len(X)) or not np.all(np.isfinite(last)) or abs(last[0] - y[-1]) > 1e-9 * max(1.0, abs(y[-1])):
            return pi
        a = float(self.alpha)
        C = _fo_cases(y, last, st["m"], st["n0"])
        q = np.array([[x0 + s * v for v in np.interp([min(a * _FO_LV, 0.9) / 2.0, 1.0 - min(a * _FO_LV, 0.9) / 2.0, 0.5], cw, z)] for x0, s, z, cw in C])
        if getattr(self, "_nonneg", False):
            q = np.maximum(q, 0.0)
        ok = np.isfinite(q).all(1) & np.isfinite(L) & np.isfinite(U) & np.isfinite(P)
        la = np.where(ok, q[:, 0], L)
        ua = np.where(ok, q[:, 1], U)
        pa = np.where(ok, q[:, 2], P)
        pr = pa
        wd = np.maximum(U - L, 0.0)
        c = _AN_CAPW * wd
        if st["k"] == 0:
            g0 = (ua - la) <= _AN_G0 * wd
            la = np.where(g0, la, L)
            ua = np.where(g0, ua, U)
        la = np.minimum(np.maximum(la, L - c), U + c)
        ua = np.maximum(np.minimum(ua, U + c), L - c)
        pa = np.clip(pa, L, U)
        wi = _fo_w(st["ci"], st["k"])
        wp = _fo_w(st["cp"], st["k"])
        st["pend"] = (P.copy(), pr, L.copy(), U.copy(), la, ua)
        return PredictionInterval(
            lower=(L + wi * (la - L)).reshape(np.shape(pi.lower)),
            upper=(U + wi * (ua - U)).reshape(np.shape(pi.upper)),
            point=(P + wp * (pa - P)).reshape(np.shape(pi.point)),
        )
    except Exception:
        self._fo = None
    return pi


def _fo_update(self, X_new, y_new):
    st = getattr(self, "_fo", None)
    if st is not None:
        try:
            yv = np.asarray(y_new, float).ravel()
            p = st["pend"]
            if not np.all(np.isfinite(yv)):
                self._fo = None
            else:
                if p is not None and len(p[0]) == len(yv):
                    a = float(self.alpha)
                    for i, g in enumerate(_FO_G):
                        st["cp"][i] += float(np.sum(np.abs(yv - (1.0 - g) * p[0] - g * p[1])))
                        l_ = p[2] + g * (p[4] - p[2])
                        u_ = p[3] + g * (p[5] - p[3])
                        st["ci"][i] += float(np.sum((u_ - l_) + 2.0 / a * np.maximum(l_ - yv, 0.0) + 2.0 / a * np.maximum(yv - u_, 0.0)))
                    st["k"] += len(yv)
                st["y"] = np.append(st["y"], yv)
                st["pend"] = None
        except Exception:
            self._fo = None
    return _fo_update0(self, X_new, y_new)


CSPUltraEngine.fit = _fo_fit
CSPUltraEngine.predict = _fo_predict
CSPUltraEngine.update = _fo_update


# ---------------- Short-History Additive Exponential-Smoothing Expert (pure NumPy) ----------------
_ES_ON = True
_ES_MIN = 20
_ES_MAX = 200
_ES_GATE = 0.9
_ES_G = np.array([0.0, 0.25, 0.5])
_ES_MEMO = {}
_ES_P = [(a, b, ph, g) for a in (0.1, 0.3, 0.6, 0.9) for b, ph in ((0.0, 0.0), (0.1, 0.95)) for g in (None, 0.1, 0.4)]


def _es_hw(z, n0, m, P):
    a = np.array([p[0] for p in P])
    b = np.array([p[1] for p in P])
    ph = np.array([p[2] for p in P])
    se = np.array([p[3] is not None for p in P])
    g = np.array([p[3] or 0.0 for p in P])
    K = len(P)
    T = len(z)
    S = np.zeros((K, m))
    lv = np.full(K, z[0])
    if se.any():
        k = 2 * m
        t = np.arange(k)
        r = z[:k] - np.polyval(np.polyfit(t, z[:k], 1), t)
        s0 = np.array([r[i::m].mean() for i in range(m)])
        S[se] = s0 - s0.mean()
        lv[se] = z[:m].mean()
    tr = np.zeros(K)
    F = np.empty((K, T))
    for i in range(T):
        q = i % m
        f = lv + ph * tr + S[:, q]
        F[:, i] = f
        e = z[i] - f
        lv = lv + ph * tr + a * e
        tr = ph * tr + a * b * e
        S[:, q] += g * (1.0 - a) * e
    return F


def _es_path(yy, n0, m):
    ms = m if (1 < m <= 60 and n0 >= 2.5 * m) else 1
    P = [p for p in _ES_P if ms > 1 or p[3] is None]
    H = [_es_hw(yy, n0, ms, P)]
    lo = yy[:n0].min()
    if lo > 0:
        z = np.log(np.maximum(yy, lo * 0.01))
        H.append(np.exp(np.minimum(_es_hw(z, n0, ms, P), z[:n0].max() + 2.0)))
    H = np.vstack(H)
    i0 = max(n0 // 3, min(2 * ms, n0 - 12), 3)
    e = np.abs(yy[None, i0:n0] - H[:, i0:n0]).mean(1)
    w = np.exp(-np.clip((e / (e.min() + 1e-12) - 1.0) * 20.0, 0.0, 50.0))
    w /= w.sum()
    f = w @ H
    r = yy - f
    sc = np.mean(np.abs(r[i0:n0])) + 1e-12
    s = np.empty(len(yy))
    c = sc
    for i in range(len(yy)):
        s[i] = 0.5 * c + 0.5 * sc
        if i >= i0:
            c = 0.85 * c + 0.15 * abs(r[i])
    return f, r / s, s, i0


def _es_use(y, m):
    n = len(y)
    if not (_ES_MIN <= n <= _ES_MAX) or not np.all(np.isfinite(y)):
        return False
    f, z, s, i0 = _es_path(y, n, m)
    nv = np.abs(np.diff(y))[i0 - 1 :].mean()
    return bool(np.abs(y[i0:] - f[i0:]).mean() < _ES_GATE * nv)


def _es_cases(y, last, m, n0):
    key = (len(y), n0, m, hash(y.tobytes()), last.tobytes())
    r = _ES_MEMO.get(key)
    if r is None:
        e = len(y)
        f, z, s, i0 = _es_path(np.concatenate([y, last[1:], last[-1:]]), n0, m)
        v = np.sort(z[i0:e])
        d = (v[-1] - v[0]) / 8.0
        v = np.concatenate([[v[0] - d], v, [v[-1] + d]])
        p = np.arange(len(v)) / (len(v) - 1)
        r = [(float(f[e + j]), float(s[e + j]), v, p) for j in range(len(last))]
        if len(_ES_MEMO) > 4:
            _ES_MEMO.clear()
        _ES_MEMO[key] = r
    return r


def _es_w(cum, k):
    if not k:
        return 0.5
    p = np.clip(-np.abs(_ES_G - 0.5) * _FO_PR - _FO_ETA * (cum - cum.min()) / ((cum.min() + 1e-3 * cum[2]) / k + 1e-300), -50.0, 50.0)
    w = np.exp(p)
    return float((w * _ES_G).sum() / w.sum())


_es_fit0 = CSPUltraEngine.fit
_es_predict0 = CSPUltraEngine.predict
_es_update0 = CSPUltraEngine.update


def _es_fit(self, X_train, y_train):
    self._es = None
    r = _es_fit0(self, X_train, y_train)
    try:
        y = np.asarray(y_train, float).ravel()
        if _ES_ON and getattr(self, "_force", None) is None and _ES_MIN <= len(y) <= _ES_MAX:
            ch = getattr(self, "choice_", None) or {}
            m = int(ch.get("declared", getattr(self, "seasonal_period", 1)) or 1)
            if _es_use(y, m):
                self._es = dict(y=y.copy(), n0=len(y), m=m, cp=np.zeros(3), ci=np.zeros(3), k=0, pend=None)
    except Exception:
        self._es = None
    return r


def _es_predict(self, X_test):
    pi = _es_predict0(self, X_test)
    st = getattr(self, "_es", None)
    if st is None:
        return pi
    try:
        st["pend"] = None
        L = np.asarray(pi.lower, float).ravel()
        U = np.asarray(pi.upper, float).ravel()
        P = np.asarray(pi.point, float).ravel()
        X = np.asarray(X_test, float)
        X = X.reshape(1, -1) if X.ndim == 1 else X
        last = X[:, self.lag1_col].astype(float)
        y = st["y"]
        if not (len(L) == len(P) == len(X)) or not np.all(np.isfinite(last)) or abs(last[0] - y[-1]) > 1e-9 * max(1.0, abs(y[-1])):
            return pi
        a = float(self.alpha)
        C = _es_cases(y, last, st["m"], st["n0"])
        q = np.array([[f + s * v for v in np.interp([a / 2.0, 1.0 - a / 2.0, 0.5], p, z)] for f, s, z, p in C])
        if getattr(self, "_nonneg", False):
            q = np.maximum(q, 0.0)
        ok = np.isfinite(q).all(1) & np.isfinite(L) & np.isfinite(U) & np.isfinite(P)
        la = np.where(ok, q[:, 0], L)
        ua = np.where(ok, q[:, 1], U)
        pr = np.where(ok, q[:, 2], P)
        wd = np.maximum(U - L, 0.0)
        if st["k"] == 0:
            g0 = (ua - la) <= _AN_G0 * wd
            la = np.where(g0, la, L)
            ua = np.where(g0, ua, U)
        la = np.minimum(np.maximum(la, L - wd), U + wd)
        ua = np.maximum(np.minimum(ua, U + wd), L - wd)
        pa = np.clip(pr, L, U)
        wi = _es_w(st["ci"], st["k"])
        wp = _es_w(st["cp"], st["k"])
        st["pend"] = (P.copy(), pr, L.copy(), U.copy(), la, ua)
        return PredictionInterval(
            lower=(L + wi * (la - L)).reshape(np.shape(pi.lower)),
            upper=(U + wi * (ua - U)).reshape(np.shape(pi.upper)),
            point=(P + wp * (pa - P)).reshape(np.shape(pi.point)),
        )
    except Exception:
        self._es = None
    return pi


def _es_update(self, X_new, y_new):
    st = getattr(self, "_es", None)
    if st is not None:
        try:
            yv = np.asarray(y_new, float).ravel()
            p = st["pend"]
            a = float(self.alpha)
            if not np.all(np.isfinite(yv)):
                self._es = None
            else:
                if p is not None and len(p[0]) == len(yv):
                    for i, g in enumerate(_ES_G):
                        st["cp"][i] += float(np.sum(np.abs(yv - (1.0 - g) * p[0] - g * p[1])))
                        l_ = p[2] + g * (p[4] - p[2])
                        u_ = p[3] + g * (p[5] - p[3])
                        st["ci"][i] += float(np.sum((u_ - l_) + 2.0 / a * np.maximum(l_ - yv, 0.0) + 2.0 / a * np.maximum(yv - u_, 0.0)))
                    st["k"] += len(yv)
                st["y"] = np.append(st["y"], yv)
                st["pend"] = None
        except Exception:
            self._es = None
    return _es_update0(self, X_new, y_new)


CSPUltraEngine.fit = _es_fit
CSPUltraEngine.predict = _es_predict
CSPUltraEngine.update = _es_update
