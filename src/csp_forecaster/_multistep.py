"""Direct multi-step (H > 1) horizon-calibrated conformal residual pools.

Replaces naive recursive 1-step point-feedback rollouts (which collapse interval
widths at H > 1) with strictly causal, distribution-free direct k-step empirical
residual pools normalized by horizon-damped local volatility.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from numpy.typing import NDArray


_MIN_POOL = 8
_MAX_POOL = 500
_VAL_ALPHAS = (0.05, 0.20, 0.50)


def _quantile_sorted(arr: NDArray[np.float64], q: float) -> float:
    n = arr.size
    if n == 0:
        return 0.0
    if n == 1:
        return float(arr[0])
    if q <= 0.0:
        return float(arr[0])
    if q >= 1.0:
        return float(arr[n - 1])
    pos = (n - 1) * q
    lo = int(pos)
    hi = lo + 1
    if hi >= n:
        return float(arr[n - 1])
    frac = pos - lo
    if frac >= 0.5:
        return float(arr[hi] - (1.0 - frac) * (arr[hi] - arr[lo]))
    return float(arr[lo] + frac * (arr[hi] - arr[lo]))


def _causal_ewm_scale(y: NDArray[np.float64], lam: float = 0.12) -> tuple[NDArray[np.float64], float]:
    """Strictly causal winsorized EWMA scale of 1-step changes plus global floor."""
    T = y.size
    if T < 3:
        return np.ones(T, dtype=np.float64), 1.0
    dy = np.abs(np.diff(y))
    s_bar = float(np.mean(dy))
    if not np.isfinite(s_bar) or s_bar <= 1e-12:
        span = float(np.max(y) - np.min(y))
        s_bar = span * 0.05 if span > 1e-12 else 1.0
    floor = max(1e-8 * max(float(np.mean(np.abs(y))), 1.0), 0.15 * s_bar)
    s = np.empty(T, dtype=np.float64)
    init = float(np.mean(dy[: min(20, dy.size)]))
    cur = max(init if np.isfinite(init) and init > 0.0 else s_bar, floor)
    s[0] = cur
    oml = 1.0 - lam
    for t in range(1, T):
        d = abs(float(y[t] - y[t - 1]))
        cap = 4.0 * cur
        cur = lam * (cap if d > cap else d) + oml * cur
        if cur < floor:
            cur = floor
        s[t] = cur
    return s, max(s_bar, floor)


def _ewm_level(y: NDArray[np.float64], alpha: float = 0.30) -> NDArray[np.float64]:
    T = y.size
    out = np.empty(T, dtype=np.float64)
    cur = float(y[0])
    out[0] = cur
    oma = 1.0 - alpha
    for t in range(1, T):
        cur = alpha * float(y[t]) + oma * cur
        out[t] = cur
    return out


def _damped_holt_states(
    y: NDArray[np.float64],
    alpha: float = 0.35,
    beta: float = 0.12,
    phi: float = 0.85,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    T = y.size
    lvl = np.empty(T, dtype=np.float64)
    trd = np.empty(T, dtype=np.float64)
    l_cur = float(y[0])
    b_cur = float(np.median(np.diff(y[: min(8, T)]))) if T >= 3 else 0.0
    if not np.isfinite(b_cur):
        b_cur = 0.0
    lvl[0], trd[0] = l_cur, b_cur
    oma = 1.0 - alpha
    omb = 1.0 - beta
    for t in range(1, T):
        pred = l_cur + phi * b_cur
        l_new = alpha * float(y[t]) + oma * pred
        b_new = beta * (l_new - l_cur) + omb * phi * b_cur
        l_cur, b_cur = l_new, b_new
        lvl[t], trd[t] = l_cur, b_cur
    return lvl, trd


def _seasonal_pool_anchor(y: NDArray[np.float64], m: int, H: int, decay: float = 0.25) -> NDArray[np.float64]:
    """Causal exponential-recency weighted seasonal pool forecast matrix (T, H)."""
    T = y.size
    F = np.empty((T, H), dtype=np.float64)
    # Build causal recency-weighted seasonal phase mean for every index t
    # phase_avg[t] = weighted mean of y[t], y[t-m], y[t-2m], ...
    # Using recurrence: S[t] = y[t] + w * S[t-m], W[t] = 1 + w * W[t-m]
    w = math.exp(-decay)
    S = np.empty(T, dtype=np.float64)
    W = np.empty(T, dtype=np.float64)
    for t in range(T):
        if t >= m:
            S[t] = y[t] + w * S[t - m]
            W[t] = 1.0 + w * W[t - m]
        else:
            S[t] = y[t]
            W[t] = 1.0
    phase_mean = S / W
    idx_base = np.arange(T, dtype=np.int64)
    for h in range(1, H + 1):
        lag = m * ((h - 1) // m + 1)
        src = idx_base + h - lag
        valid = src >= 0
        F[:, h - 1] = np.where(valid, phase_mean[np.maximum(src, 0)], y)
    return F


def _build_anchor_matrix(
    name: str,
    y: NDArray[np.float64],
    H: int,
    ewm: NDArray[np.float64],
    hl: NDArray[np.float64],
    hb: NDArray[np.float64],
    phi: float = 0.85,
) -> NDArray[np.float64]:
    """Build strictly causal (T, H) forecast matrix: row t predicts y[t+1..t+H] using y[:t+1]."""
    T = y.size
    if name == "rw":
        return np.repeat(y[:, None], H, axis=1)
    if name == "ewm":
        return np.repeat(ewm[:, None], H, axis=1)
    if name == "dholt":
        ks = np.arange(1, H + 1, dtype=np.float64)
        # sum_{j=1}^k phi^j = phi * (1 - phi^k) / (1 - phi)
        phi_sum = phi * (1.0 - np.power(phi, ks)) / (1.0 - phi)
        return hl[:, None] + hb[:, None] * phi_sum[None, :]
    if name.startswith("seas_pool_"):
        m = int(name.split("_")[-1])
        return _seasonal_pool_anchor(y, m, H, decay=0.25)
    if name.startswith("seas_adj_"):
        m = int(name.split("_")[-1])
        F = np.empty((T, H), dtype=np.float64)
        idx = np.arange(T, dtype=np.int64)
        for h in range(1, H + 1):
            lag = m * ((h - 1) // m + 1)
            src = idx + h - lag
            valid = src >= 0
            src_c = np.maximum(src, 0)
            damp = math.exp(-float(h) / max(2.0 * m, 6.0))
            shift = (ewm - ewm[src_c]) * damp
            F[:, h - 1] = np.where(valid, y[src_c] + shift, ewm)
        return F
    if name.startswith("seas_"):
        m = int(name.split("_")[-1])
        F = np.empty((T, H), dtype=np.float64)
        idx = np.arange(T, dtype=np.int64)
        for h in range(1, H + 1):
            lag = m * ((h - 1) // m + 1)
            src = idx + h - lag
            valid = src >= 0
            F[:, h - 1] = np.where(valid, y[np.maximum(src, 0)], y)
        return F
    raise ValueError(f"Unknown anchor {name}")


def _anchor_family(name: str) -> str:
    return "seas" if name.startswith("seas_") else "local"


def _horizon_scale_weights(H: int) -> NDArray[np.float64]:
    tau = max(4.0, 0.5 * float(H))
    ks = np.arange(H, dtype=np.float64)
    return np.exp(-ks / tau)


def _compute_sorted_pools(
    y: NDArray[np.float64],
    F: NDArray[np.float64],
    s: NDArray[np.float64],
    s_bar: float,
    t_end: int,
    H: int,
    w_k: NDArray[np.float64],
) -> list[NDArray[np.float64]]:
    """Collect sorted strictly causal volatility-normalized direct k-step residuals up to index t_end."""
    # Origins t for step k (1-indexed) must satisfy t + k <= t_end (i.e. t <= t_end - k)
    pools: list[NDArray[np.float64]] = []
    raw_by_k: list[NDArray[np.float64]] = []
    for k in range(1, H + 1):
        max_t = t_end - k
        if max_t >= 0:
            t_start = max(0, max_t - _MAX_POOL + 1)
            ts = np.arange(t_start, max_t + 1, dtype=np.int64)
            err = y[ts + k] - F[ts, k - 1]
            sig = w_k[k - 1] * s[ts] + (1.0 - w_k[k - 1]) * s_bar
            z = err / np.maximum(sig, 1e-12)
            z = z[np.isfinite(z)]
            z = np.clip(z, -50.0, 50.0)
        else:
            z = np.empty(0, dtype=np.float64)
        raw_by_k.append(z)

    # Starvation guard: if horizon k has < _MIN_POOL residuals, borrow longest usable lag l < k scaled by sqrt(k/l)
    for k in range(1, H + 1):
        z = raw_by_k[k - 1]
        if z.size < _MIN_POOL:
            best_l = 0
            for l in range(k - 1, 0, -1):
                if raw_by_k[l - 1].size >= _MIN_POOL:
                    best_l = l
                    break
            if best_l > 0:
                z = raw_by_k[best_l - 1] * math.sqrt(float(k) / float(best_l))
            elif raw_by_k[0].size > 0:
                z = raw_by_k[0] * math.sqrt(float(k))
            else:
                z = np.array([0.0], dtype=np.float64)
        pools.append(np.sort(z))
    return pools


def _score_anchor_causal(
    y: NDArray[np.float64],
    F: NDArray[np.float64],
    s: NDArray[np.float64],
    s_bar: float,
    H: int,
    w_k: NDArray[np.float64],
    origins: NDArray[np.int64],
) -> float:
    """Strictly causal rolling-origin WIS score of a direct H-step conformalized anchor."""
    total = 0.0
    n_ok = 0
    for t0 in origins:
        t0_i = int(t0)
        # Only residuals fully observed by t0_i (i.e. t + k <= t0_i)
        pools = _compute_sorted_pools(y, F, s, s_bar, t0_i, H, w_k)
        sig_T = w_k * s[t0_i] + (1.0 - w_k) * s_bar
        actual = y[t0_i + 1 : t0_i + 1 + H]
        pred_base = F[t0_i]
        q50 = np.array([_quantile_sorted(pools[k], 0.5) for k in range(H)], dtype=np.float64)
        med = pred_base + sig_T * q50
        wis = 0.5 * np.abs(actual - med)
        for a in _VAL_ALPHAS:
            lo = np.empty(H, dtype=np.float64)
            hi = np.empty(H, dtype=np.float64)
            for k in range(H):
                nk = pools[k].size
                ql_p = max(0.0, min(0.5, math.floor((nk + 1) * (a * 0.5)) / max(nk, 1)))
                qh_p = max(0.5, min(1.0, math.ceil((nk + 1) * (1.0 - a * 0.5)) / max(nk, 1)))
                lo[k] = pred_base[k] + sig_T[k] * _quantile_sorted(pools[k], ql_p)
                hi[k] = pred_base[k] + sig_T[k] * _quantile_sorted(pools[k], qh_p)
            wis = wis + (a * 0.5) * (hi - lo) + np.maximum(lo - actual, 0.0) + np.maximum(actual - hi, 0.0)
        val = float(np.mean(wis)) / (len(_VAL_ALPHAS) + 0.5)
        if np.isfinite(val):
            total += val
            n_ok += 1
    return total / n_ok if n_ok > 0 else float("inf")


class DirectMultiStepModel:
    """Cached direct H-step horizon-calibrated conformal model for a single forecast origin."""

    def __init__(
        self,
        history: NDArray[np.float64],
        H: int,
        seasonal_candidates: Sequence[int] = (1,),
        nonneg: bool = False,
    ) -> None:
        self.H = int(H)
        self.nonneg = bool(nonneg)
        y = np.asarray(history, dtype=np.float64).ravel()
        T = y.size
        s, s_bar = _causal_ewm_scale(y)
        w_k = _horizon_scale_weights(self.H)
        ewm = _ewm_level(y, alpha=0.30)
        hl, hb = _damped_holt_states(y, alpha=0.35, beta=0.12, phi=0.85)

        # Build candidate anchor list
        cands: list[str] = ["rw", "ewm", "dholt"]
        seen_m: set[int] = set()
        for mc in seasonal_candidates:
            m_i = int(mc)
            if m_i > 1 and m_i not in seen_m and T >= 2 * m_i + 4:
                seen_m.add(m_i)
                cands.append(f"seas_{m_i}")
                cands.append(f"seas_adj_{m_i}")
                cands.append(f"seas_pool_{m_i}")

        F_map = {name: _build_anchor_matrix(name, y, self.H, ewm, hl, hb) for name in cands}

        # Select winning anchor (and optional diverse mate) by strictly causal rolling-origin WIS
        max_orig = T - 1 - self.H
        min_orig = max(12, int(0.55 * T))
        if max_orig >= min_orig + 3:
            all_orig = np.arange(min_orig, max_orig + 1, dtype=np.int64)
            n_eval = min(all_orig.size, 24)
            origins = all_orig[np.linspace(0, all_orig.size - 1, n_eval).round().astype(int)]
            scores = {name: _score_anchor_causal(y, F_map[name], s, s_bar, self.H, w_k, origins) for name in cands}
            best = min(cands, key=lambda n: (scores[n], n != "rw"))
            best_sc = scores[best]
            best_fam = _anchor_family(best)
            # Optional near-tie diverse ensemble (same philosophy as CSP+ / CSP-Ultra)
            alt = [
                (scores[n], n)
                for n in cands
                if _anchor_family(n) != best_fam and np.isfinite(scores[n]) and scores[n] <= 1.04 * best_sc
            ]
            if alt:
                mate_sc, mate = min(alt)
                mw = float(np.clip(best_sc / (best_sc + mate_sc), 0.35, 0.50)) if (best_sc + mate_sc) > 0 else 0.5
                F_use = (1.0 - mw) * F_map[best] + mw * F_map[mate]
                self.anchor_name_ = f"{best}+{mate}"
            else:
                F_use = F_map[best]
                self.anchor_name_ = best
        else:
            # Very short series: prefer seasonal_adj if strong lag-m ACF, else dholt/rw
            pick = "dholt" if T >= 10 else "rw"
            for m_i in sorted(seen_m):
                if T >= 2 * m_i + 4:
                    y0, y1 = y[:-m_i], y[m_i:]
                    if np.std(y0) > 1e-12 and np.std(y1) > 1e-12:
                        acf_m = float(np.corrcoef(y0, y1)[0, 1])
                        if np.isfinite(acf_m) and acf_m >= 0.45:
                            pick = f"seas_adj_{m_i}"
                            break
            F_use = F_map[pick]
            self.anchor_name_ = pick

        self._base_pred = F_use[T - 1].copy()
        self._sig_T = w_k * s[T - 1] + (1.0 - w_k) * s_bar
        self._pools = _compute_sorted_pools(y, F_use, s, s_bar, T - 1, self.H, w_k)

    def predict_interval(self, alpha: float) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        a = float(np.clip(alpha, 1e-6, 0.999))
        H = self.H
        lo = np.empty(H, dtype=np.float64)
        hi = np.empty(H, dtype=np.float64)
        pt = np.empty(H, dtype=np.float64)
        for k in range(H):
            pool = self._pools[k]
            nk = pool.size
            # Finite-sample conformal quantile indices (guarantees validity & exact monotonicity across alphas)
            ql_p = max(0.0, min(0.5, math.floor((nk + 1) * (a * 0.5)) / max(nk, 1)))
            qh_p = max(0.5, min(1.0, math.ceil((nk + 1) * (1.0 - a * 0.5)) / max(nk, 1)))
            b = float(self._base_pred[k])
            sc = float(self._sig_T[k])
            lo[k] = b + sc * _quantile_sorted(pool, ql_p)
            hi[k] = b + sc * _quantile_sorted(pool, qh_p)
            pt[k] = b + sc * _quantile_sorted(pool, 0.5)
        if self.nonneg:
            lo = np.maximum(lo, 0.0)
            hi = np.maximum(hi, 0.0)
            pt = np.maximum(pt, 0.0)
        # Strict non-crossing safety
        pt = np.clip(pt, lo, hi)
        return lo, hi, pt

    def predict_quantiles(self, quantiles: Sequence[float]) -> dict[float, NDArray[np.float64]]:
        qs = [float(q) for q in quantiles]
        H = self.H
        out: dict[float, NDArray[np.float64]] = {}
        for q in qs:
            arr = np.empty(H, dtype=np.float64)
            for k in range(H):
                pool = self._pools[k]
                nk = pool.size
                if q < 0.5:
                    qp = max(0.0, min(0.5, math.floor((nk + 1) * q) / max(nk, 1)))
                elif q > 0.5:
                    qp = max(0.5, min(1.0, math.ceil((nk + 1) * q) / max(nk, 1)))
                else:
                    qp = 0.5
                arr[k] = float(self._base_pred[k]) + float(self._sig_T[k]) * _quantile_sorted(pool, qp)
            if self.nonneg:
                arr = np.maximum(arr, 0.0)
            out[q] = arr
        # Guarantee strict cross-quantile monotonicity
        sorted_qs = sorted(qs)
        if len(sorted_qs) > 1:
            mat = np.vstack([out[q] for q in sorted_qs])
            mat = np.maximum.accumulate(mat, axis=0)
            for idx, q in enumerate(sorted_qs):
                out[q] = mat[idx]
        return out
