"""CSP+ (CSPPlusEngine): Verified balanced adaptive multi-pool Conformal Seasonal Pools."""

from __future__ import annotations

import copy
import numpy as np
from ._adapters import CSPAutoACF, PredictionInterval, VAL_ALPHAS, _diff_X, _wis


CAL_ON = True
CAL_MIN_ALPHA = 0.2
GRID = tuple(float(g) for g in np.round(np.arange(0.2, 0.951, 0.025), 3))
OUTER_CAL = True
GRID_OUT = (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.125, 0.15, 0.175)
MAX_SHIFT = 0.25
EWM_A = (0.5, 0.15, 0.05)
AR_ON = True
AR_MARGIN = 0.97
SC_A = (1.0, 0.5, 0.15, 0.05)
ACI_ON = True; ACI_G = 0.02; ACI_LO = 0.5; ACI_HI = 1.5
COMB_ON = True; COMB_MARGIN = 1.02
QR_ON = True
FAST_SCORE = True
AR_MAX_FLAT = 0.5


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
        X = np.asarray(X, float); n = len(X); lo = np.empty(n); hi = np.empty(n); pt = np.empty(n); e = self.e
        for i in range(n):
            if i > 0: e = np.append(e, X[i, 0])[-self.POOL:]
            lo[i], hi[i], pt[i] = np.quantile(e, [self.alpha / 2, 1 - self.alpha / 2, 0.5])
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas); lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n); e = self.e
        qs = [a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5]
        for i in range(n):
            if i > 0: e = np.append(e, X[i, 0])[-self.POOL:]
            q = np.quantile(e, qs); lo[:, i], hi[:, i], pt[i] = q[:K], q[K:2 * K], q[-1]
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
        X = np.asarray(X, float); pt = self._pt(X); n = len(X); lo = np.empty(n); hi = np.empty(n); e = self.e
        for i in range(n):
            if i > 0: e = np.append(e, X[i, 0] - pt[i - 1])[-self.POOL:]
            ql, qh = np.quantile(e, [self.alpha / 2, 1 - self.alpha / 2]); lo[i], hi[i] = pt[i] + ql, pt[i] + qh
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); pt = self._pt(X); n = len(X); K = len(alphas); lo = np.empty((K, n)); hi = np.empty((K, n)); e = self.e
        qs = [a / 2 for a in alphas] + [1 - a / 2 for a in alphas]
        for i in range(n):
            if i > 0: e = np.append(e, X[i, 0] - pt[i - 1])[-self.POOL:]
            q = np.quantile(e, qs); lo[:, i], hi[:, i] = pt[i] + q[:K], pt[i] + q[K:]
        return lo, hi, pt
    def update(self, X, y): self.e = np.append(self.e, np.asarray(y, float) - self._pt(X))[-self.POOL:]


class ScaledPool:
    """Adaptive conformal residual pool."""
    LAM = 0.1; POOL = 1000
    def __init__(self, alpha, a): self.alpha = alpha; self.a = a
    def _step(self, st, x_prev, y):
        anc = self.a * x_prev + (1 - self.a) * st[0]; r = y - anc; z = float(np.clip(r / max(st[1], st[3]), -50.0, 50.0))
        st[2].append(z); st[1] = self.LAM * abs(r) + (1 - self.LAM) * st[1]; st[0] = anc
    def fit(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float); d = np.abs(np.diff(y[:200])) if len(y) > 2 else np.ones(1)
        floor = max(1e-12, 1e-6 * float(np.mean(np.abs(y)))); s0 = max(float(np.mean(d)), floor)
        self.st = [X[0, 0], s0, [], floor]
        for i in range(len(y)): self._step(self.st, X[i, 0], y[i])
        self.st[2] = self.st[2][-self.POOL:]; return self
    def predict(self, X):
        X = np.asarray(X, float); n = len(X); st = [self.st[0], self.st[1], list(self.st[2]), self.st[3]]
        lo = np.empty(n); hi = np.empty(n); pt = np.empty(n)
        for i in range(n):
            anc = self.a * X[i, 0] + (1 - self.a) * st[0]; sc = max(st[1], st[3]); z = np.asarray(st[2][-self.POOL:])
            ql, qh, qm = np.quantile(z, [self.alpha / 2, 1 - self.alpha / 2, 0.5]); lo[i], hi[i], pt[i] = anc + sc * ql, anc + sc * qh, anc + sc * qm
            if i + 1 < n: self._step(st, X[i, 0], X[i + 1, 0])
        return PredictionInterval(lower=lo, upper=hi, point=pt)
    def predict_multi(self, X, alphas):
        X = np.asarray(X, float); n = len(X); K = len(alphas); st = [self.st[0], self.st[1], list(self.st[2]), self.st[3]]
        lo = np.empty((K, n)); hi = np.empty((K, n)); pt = np.empty(n); qs = [a / 2 for a in alphas] + [1 - a / 2 for a in alphas] + [0.5]
        for i in range(n):
            anc = self.a * X[i, 0] + (1 - self.a) * st[0]; sc = max(st[1], st[3]); z = np.asarray(st[2][-self.POOL:])
            q = np.quantile(z, qs); lo[:, i], hi[:, i], pt[i] = anc + sc * q[:K], anc + sc * q[K:2 * K], anc + sc * q[-1]
            if i + 1 < n: self._step(st, X[i, 0], X[i + 1, 0])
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
        L = np.empty(n); U = np.empty(n)
        for i in range(n):
            if i > 0:
                ti = (X[i, 0] - X[i - 1, 0]) / self.s; sc = np.append(sc, max(lo[i - 1] - ti, ti - hi[i - 1]))[-self.POOL:]
            c = np.quantile(sc, min(1.0, (1 - a) * (1 + 1 / len(sc))))
            l, u = lo[i] - c, hi[i] + c
            if l > u: l = u = 0.5 * (l + u)
            L[i], U[i] = l, u
        pt = np.clip(G[:, len(self.TAUS) // 2], L, U)
        return PredictionInterval(lower=X[:, 0] + self.s * L, upper=X[:, 0] + self.s * U, point=X[:, 0] + self.s * pt)
    def update(self, X, y):
        X = np.asarray(X, float); y = np.asarray(y, float).ravel()
        self.Q = np.vstack([self.Q, self._grid(X)])[-self.POOL:]; self.t = np.append(self.t, (y - X[:, 0]) / self.s)[-self.POOL:]


class QRPool8(QRPool):
    P = 8


class GBQPool(QRPool):
    """Adaptive conformal residual pool."""
    P = 8; GB_IT = 60
    _h = (0.025, 0.1, 0.25)
    TAUS = np.array(_h + (0.5,) + tuple(1 - t for t in reversed(_h)))
    def _fitq(self, A, t):
        from sklearn.ensemble import HistGradientBoostingRegressor as HGB
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            from contextlib import nullcontext as threadpool_limits
        with threadpool_limits(limits=1):
            return [HGB(loss="quantile", quantile=float(tau), max_iter=self.GB_IT, max_depth=3, learning_rate=0.1, min_samples_leaf=20,
                        early_stopping=False, random_state=0).fit(A[:, 1:], t) for tau in self.TAUS]
    def _grid(self, X):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:
            from contextlib import nullcontext as threadpool_limits
        F = self._feat(X)[:, 1:]
        with threadpool_limits(limits=1):
            return np.sort(np.column_stack([m.predict(F) for m in self.W]), axis=1)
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
        tb = (X[1:, 0] - X[:-1, 0]) / self.s; n0 = len(self.t)
        for k, a in enumerate(alphas):
            a = float(a); gl, gh = self._at(G, a); plo, phi = self._at(self.Q, a); sc = np.maximum(plo - self.t, self.t - phi)
            if n > 1: sc = np.concatenate([sc, np.maximum(gl[:-1] - tb, tb - gh[:-1])])
            for i in range(n):
                w = sc[max(0, n0 + i - self.POOL):n0 + i]; c = np.quantile(w, min(1.0, (1 - a) * (1 + 1 / len(w))))
                l, u = gl[i] - c, gh[i] + c
                if l > u: l = u = 0.5 * (l + u)
                lo[k, i], hi[k, i] = l, u
        return X[:, 0] + self.s * lo, X[:, 0] + self.s * hi, X[:, 0] + self.s * G[:, len(self.TAUS) // 2]


GB_ON = True; GB_MIN_COLS = 24; GB_MIN_ROWS = 1000
GB_SEASONS = (1, 1440)
QR8_ON = True
def _raw(mode): return mode in ("ar", "qr", "qr8", "gbq") or mode.startswith("sc")


class CSPPlusEngine(CSPAutoACF):
    _mk_mode = "level"
    def _make(self, season, alpha):
        if self._mk_mode.startswith("ewm"): return EWMPool(alpha)
        if self._mk_mode == "ar": return ARPool(alpha)
        if self._mk_mode == "qr": return QRPool(alpha)
        if self._mk_mode == "qr8": return QRPool8(alpha)
        if self._mk_mode == "gbq": return GBQPool(alpha)
        if self._mk_mode.startswith("sc"): return ScaledPool(alpha, float(self._mk_mode[2:]))
        return CSPAutoACF._make(self, season, alpha)
    def _score(self, mode, season, X, y, v):
        if FAST_SCORE and (mode.startswith("ewm") or mode.startswith("sc") or mode in ("ar", "gbq")):
            Xt, yt, bt = self._target(mode, X, y); n = len(yt); a0 = n - v
            self._mk_mode = mode
            try: mdl = self._make(season, VAL_ALPHAS[0])
            finally: self._mk_mode = "level"
            mdl.fit(Xt[:a0], yt[:a0]); K = len(VAL_ALPHAS); lo = np.empty((K, v)); hi = np.empty((K, v)); pt = np.empty(v)
            for s in range(0, v, self.val_batch):
                e = min(s + self.val_batch, v); Xb, yb = Xt[a0 + s:a0 + e], yt[a0 + s:a0 + e]
                lo[:, s:e], hi[:, s:e], pt[s:e] = mdl.predict_multi(Xb, VAL_ALPHAS); mdl.update(Xb, yb)
            b = bt[a0:]
            return _wis(y[a0:], lo + b, hi + b, pt + b, VAL_ALPHAS)
        self._mk_mode = mode
        try: return CSPAutoACF._score(self, mode, season, X, y, v)
        finally: self._mk_mode = "level"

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
        return ["level"] + (["diff"] if X.shape[1] >= 2 else []) + [f"ewm{a}" for a in EWM_A] + (["ar"] if AR_ON and X.shape[1] >= 2 else []) + (["qr"] if QR_ON and X.shape[1] >= 3 else []) + (["qr8"] if QR_ON and QR8_ON and X.shape[1] >= 9 else []) + (["gbq"] if GB_ON and X.shape[1] >= GB_MIN_COLS and len(X) >= GB_MIN_ROWS and not isinstance(self.seasonal_period, str) and int(self.seasonal_period) in GB_SEASONS else []) + [f"sc{a}" for a in SC_A]

    def fit(self, X_train, y_train):
        X = np.asarray(X_train, float); X = X.reshape(-1, 1) if X.ndim == 1 else X; y = np.asarray(y_train, float).ravel()
        self._ytr = y; h = len(y)
        forced = getattr(self, "_force", None); proto = None
        if COMB_ON and forced is None:
            self.__dict__.pop("mate_", None); self.__dict__.pop("_last", None); proto = copy.deepcopy(self)
        m = int(X.shape[1]) if isinstance(self.seasonal_period, str) and X.shape[1] >= 2 else (1 if isinstance(self.seasonal_period, str) else int(self.seasonal_period))
        v = int(min(self.val_max, h // 5)); scores = {}
        if v >= 20 and forced is None:
            for mode in self._modes(X):
                for c in ([1] if mode.startswith("ewm") or _raw(mode) else self._candidates(m, h - v)):
                    try: scores[(mode, c)] = self._score(mode, c, X, y, v)
                    except Exception: scores[(mode, c)] = np.inf
        if ("ar", 1) in scores or ("qr", 1) in scores or ("qr8", 1) in scores or ("gbq", 1) in scores:
            d = np.diff(y[:h - v]); flat = float(np.mean(np.abs(d) <= 1e-9 * (np.abs(y).max() + 1e-12))) if len(d) else 1.0
            rest = [s for k, s in scores.items() if k[0] not in ("ar", "qr", "qr8", "gbq")]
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
        self.mate_ = None
        if proto is not None and np.isfinite(scores.get((mode, season), np.inf)):
            alt = [(sc, k[1], k) for k, sc in scores.items() if k[0] != mode and np.isfinite(sc) and sc <= COMB_MARGIN * scores[(mode, season)]]
            if alt:
                try:
                    proto._force = min(alt)[2]; proto.fit(X_train, y_train); self.mate_ = proto; self.choice_["mate"] = f"{proto._force[0]}_{proto._force[1]}"
                except Exception: self.mate_ = None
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
                pi = PredictionInterval(lower=np.where(ok, 0.5 * (L + l2), L), upper=np.where(ok, 0.5 * (U + u2), U), point=np.where(ok, 0.5 * (P + p2), P))
            except Exception: self.mate_ = None
        self._last = (np.asarray(pi.lower, float), np.asarray(pi.upper, float)); return pi

    def update(self, X_new, y_new):
        last = getattr(self, "_last", None)
        if ACI_ON and last is not None:
            y = np.asarray(y_new, float).ravel(); lo, up = last
            if len(y) == len(lo):
                miss = ((y < lo) | (y > up)).astype(float); a = self.alpha
                self._aci = float(np.clip(getattr(self, "_aci", 0.0) + ACI_G * np.sum(a - miss), a * (ACI_LO - 1), a * (ACI_HI - 1)))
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
        Xt, yt, bt = self._target(mode, X, y); n = len(yt); a0 = n - v
        self._mk_mode = mode; base = self._make(season, alphas[0]); self._mk_mode = "level"; base.fit(Xt[:a0], yt[:a0])
        if FAST_SCORE and hasattr(base, "predict_multi"):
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
        if not getattr(self, "cal_", None): return alpha
        need = (1 - alpha) + 0.5 * np.sqrt(alpha * (1 - alpha) / self._v)
        if alpha < CAL_MIN_ALPHA - 1e-9:
            if not OUTER_CAL: return alpha
            band = [g for g in sorted(self.cal_) if alpha / 2 - 1e-9 <= g <= alpha + 1e-9]
            if not band: return alpha
            ok = [g for g in band if self.cal_[g] >= need]
            return max(ok) if ok else min(band)
        ok = [g for g, c in self.cal_.items() if alpha - 1e-9 <= g <= alpha + MAX_SHIFT + 1e-9 and c >= need]
        return max(ok) if ok else alpha
