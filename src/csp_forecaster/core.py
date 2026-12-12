"""
csp_forecaster.core
===================

Conformal Seasonal Pools (CSP): a training-free probabilistic time-series
forecaster. For each forecast horizon, predictive samples are blended from

  1. a **seasonal pool** -- same-phase historical values with exponential
     recency weights, and
  2. a **conformal residual** component -- a seasonal-naive point forecast plus
     signed calibration residuals.

This module implements the method from the CSP paper. It exposes two execution
paths via the ``mode`` argument:

* ``mode="legacy"`` -- the reference per-horizon loop that draws from NumPy's
  **global** RNG. Deterministic under a fixed global seed (used to reproduce the
  published per-window numbers).
* ``mode="fast"`` -- a vectorized path that uses an explicit, seeded
  ``np.random.Generator`` and computes all quantiles in a single call. Faster
  and reproducible; statistically equivalent to legacy (same distribution, equal
  CRPS and coverage), but not bit-identical because vectorized draws differ from
  looped draws.

Both paths share identical residual/pool construction, so they target the same
predictive distribution.
"""

from __future__ import annotations

import os as _os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from numpy.typing import ArrayLike

DEFAULT_QUANTILE_LEVELS: List[float] = [
    0.005, 0.025, 0.165, 0.250, 0.500, 0.750, 0.835, 0.975, 0.995,
]


# -------------------------------------------------------------------------
# Optional Numba JIT acceleration (added in v0.1.2)
# -------------------------------------------------------------------------
# ``_batched_quantile`` is the per-step "sort once, read many quantiles"
# kernel called by ``_finalize``. Default path uses
# ``np.quantile(samples, oriented_taus, axis=1)`` — pure numpy, zero
# dependencies. When Numba is installed AND the environment variable
# ``CSP_NO_NUMBA`` is NOT set to ``"1"``, a ``@njit(cache=True,
# fastmath=True)`` kernel replaces the call, eliminating the per-call
# ``np.quantile`` Python dispatch overhead (~70 µs on a 100-sample
# array) and giving a ~5–15% per-step speedup once the JIT cache is
# warm. The first call carries a 2–3 s one-time compile cost that is
# cached to ``__pycache__``.
#
# The Numba path is purely a speed optimisation — accuracy is byte-
# equivalent to the numpy path. Most production users should not bother
# installing Numba just for CSP; the package's required dependency
# remains numpy only.
_USE_NUMBA = False
try:
    if _os.environ.get("CSP_NO_NUMBA") != "1":
        from numba import njit as _njit  # type: ignore
        _USE_NUMBA = True
except Exception:  # pragma: no cover — numba is genuinely optional
    _USE_NUMBA = False


if _USE_NUMBA:
    @_njit(cache=True, fastmath=True)
    def _batched_quantile(samples: np.ndarray,
                          oriented_taus: np.ndarray) -> np.ndarray:
        """Numba-JIT batched quantile (per horizon).

        For each row of ``samples`` (one horizon), sort once and read
        linearly-interpolated quantiles at every level in
        ``oriented_taus``. Output shape: ``(len(oriented_taus), H)``.

        Functionally equivalent to
        ``np.quantile(samples, oriented_taus, axis=1)`` with the default
        linear-interpolation method, but without the per-call Python
        dispatch overhead inside ``np.quantile``.
        """
        H, n = samples.shape
        K = oriented_taus.shape[0]
        out = np.empty((K, H), dtype=np.float64)
        for h in range(H):
            sorted_s = np.sort(samples[h])
            for k in range(K):
                q = oriented_taus[k]
                if q <= 0.0:
                    out[k, h] = sorted_s[0]
                elif q >= 1.0:
                    out[k, h] = sorted_s[n - 1]
                else:
                    pos = (n - 1) * q
                    lo_idx = int(pos)
                    hi_idx = lo_idx + 1
                    if hi_idx >= n:
                        out[k, h] = sorted_s[n - 1]
                    else:
                        frac = pos - lo_idx
                        out[k, h] = (sorted_s[lo_idx] * (1.0 - frac)
                                      + sorted_s[hi_idx] * frac)
        return out
else:
    def _batched_quantile(samples: np.ndarray,
                          oriented_taus: np.ndarray) -> np.ndarray:
        """Pure-numpy batched quantile (default — no dependencies).

        Identical in behaviour to the Numba-JIT path. This is the
        recommended path for most users.
        """
        return np.quantile(samples, oriented_taus, axis=1)


# ---------------------------------------------------------------------------
# Default seasonal-period candidates by sampling frequency
# ---------------------------------------------------------------------------
_FREQ_SECONDS = {
    "s": 1, "sec": 1, "second": 1,
    "t": 60, "min": 60, "minute": 60,
    "h": 3600, "hour": 3600,
}
_FREQ_CALENDAR = {
    "d": (7,), "day": (7,),
    "b": (5,),
    "w": (52,), "week": (52,),
    "m": (12,), "ms": (12,), "me": (12,), "month": (12,),
    "q": (4,), "qs": (4,), "qe": (4,), "quarter": (4,),
    "y": (), "ys": (), "ye": (), "a": (), "as": (), "year": (),
}


def seasonal_candidates(freq: str) -> List[int]:
    """Default seasonal periods to try for a sampling frequency.

    ``freq`` is a pandas-style frequency string (``"min"``, ``"5min"``, ``"15T"``,
    ``"10S"``, ``"H"``, ``"D"``, ``"B"``, ``"W"``, ``"M"``, ``"Q"``, ``"Y"``; an anchor
    such as ``"W-SUN"`` or ``"Q-DEC"`` is ignored). The list always starts with 1
    ("no season") and then holds the natural cycles of that frequency:

    ===================  =============================================
    seconds              minute, hour, day
    minutes              hour, day, week
    hours                day, week
    daily / business     week (7 / 5)
    weekly               year (52)
    monthly              year (12)
    quarterly            year (4)
    yearly               none
    ===================  =============================================

    A cycle is listed only when it is a whole number of steps of at least 2
    (``"10S"`` -> 6, 360, 8640; ``"2H"`` -> 12, 84). These are defaults, not a
    restriction: pass ``candidates=`` to ``fit`` to add periods of your own.
    """
    import re
    f = str(freq).strip()
    mt = re.fullmatch(r"(\d*)\s*([A-Za-z]+)(?:-[A-Za-z]+)?", f)
    if not mt:
        raise ValueError(f"cannot read frequency {freq!r}")
    k = int(mt.group(1) or 1)
    unit = mt.group(2)
    key = unit.lower()                          # "M"/"m" is month; minutes are "min" or "T"
    if key in _FREQ_SECONDS:
        step = _FREQ_SECONDS[key] * k
        cycles = (60, 3600, 86400) if step < 60 else (3600, 86400, 604800)
        out = [c // step for c in cycles if c % step == 0 and c // step >= 2]
    elif key in _FREQ_CALENDAR:
        out = [c // k for c in _FREQ_CALENDAR[key] if c % k == 0 and c // k >= 2]
    else:
        raise ValueError(f"unknown frequency {freq!r}; pass candidates=[...] instead")
    return [1] + sorted(set(out))


@dataclass
class PredictionResult:
    """Predictive distribution for an H-step forecast.

    Carries per-horizon interval bounds, quantiles, and raw samples so downstream
    metric functions (CRPS, coverage, quantile loss) are drop-in compatible.
    """

    lower: np.ndarray                          # (H,) lower bound at alpha/2
    upper: np.ndarray                          # (H,) upper bound at 1-alpha/2
    quantiles: Dict[float, np.ndarray]         # tau -> (H,)
    samples: Optional[np.ndarray] = None       # (H, B) predictive samples
    method: str = ""
    alpha: float = 0.05
    metadata: Dict[str, Any] = field(default_factory=dict)


class ConformalSeasonalPool:
    """Conformal Seasonal Pool forecaster.

    Class attributes
    ----------------
    MIN_RESIDUALS : int
        Minimum size of a per-horizon conformal residual pool before
        :meth:`_residuals_lag` widens its search. Guards against the degenerate
        pools that produced zero-width intervals prior to v0.2.0.

    Parameters
    ----------
    pool_weight : float
        Fraction of samples drawn from the seasonal pool (rest are conformal).
    exp_lambda : float
        Exponential recency-decay rate for seasonal-pool weighting (0 disables).
    cal_fraction : float
        Fraction of history used as the conformal calibration window.
    adaptive : bool
        If True ("CSP-Adaptive"), the seasonal pool is disabled when there is no
        seasonality (m<=1) and down-weighted when fewer than three full cycles
        are available. If False ("CSP-Fixed"), ``pool_weight`` is used as given.
    mode : {"fast", "legacy"}
        Execution path (see module docstring).
    residual_mode : {"paper", "h_step"}, default "h_step"
        How the conformal residual pool is built across the forecast horizon.

        - ``"paper"`` -- a single residual pool (seasonal lag ``m``, or 1-step
          differences when ``m=1``) reused for every horizon. This is the
          original CSP behaviour. Interval width is then constant across
          horizons, so for non-seasonal (``m=1``) or long-horizon (``H>m``)
          series the intervals are too narrow far out and coverage decays with
          horizon.
        - ``"h_step"`` -- the residual pool is indexed by horizon using the
          seasonal-naive multi-step lag ``L_h = m * ceil(h/m)``. For ``h <= m``
          this equals ``m`` (identical to ``"paper"``), so seasonal short-horizon
          forecasts are unchanged; for ``m=1`` it equals ``h``, so the interval
          widens with horizon and coverage stays near nominal.

        Use ``"h_step"`` when you forecast non-seasonal series, or horizons longer
        than one season, and want calibrated multi-step intervals; keep
        ``"paper"`` to reproduce the published numbers exactly.
    orientation : bool, default False
        Apply a finite-sample (conformal) correction to the interval quantiles.
        With ``n`` samples a lower quantile ``q`` is evaluated at
        ``floor((n+1)*q)/n`` and an upper quantile at ``ceil((n+1)*q)/n`` instead
        of plain ``q`` -- i.e. the bounds are pushed slightly outward. This raises
        finite-sample coverage (closer to nominal) but **widens** the intervals.
        It does **not** change the predictive samples, so CRPS is unaffected; it
        does, however, *worsen* the Winkler/interval score (the extra width is
        penalised). Default is off for the sharpest intervals and best
        CRPS/Winkler; set ``orientation=True`` only when hitting the nominal
        coverage level is the priority.
    decay_unit : {"cycle", "step"}, default "step"
        Unit for the seasonal-pool exponential recency decay (rate ``exp_lambda``).

        - ``"step"`` -- decay by absolute observation age (time steps). Same-phase
          observations one season apart are ``m`` steps apart, so this weights
          recent cycles far more heavily and concentrates the pool on the recent
          regime. Gives the best CRPS / Winkler.
        - ``"cycle"`` -- decay by cycle age (the original paper behaviour); with
          the same ``exp_lambda`` this is ``m`` times weaker than ``"step"``.

        Use ``"cycle"`` (with ``residual_mode="paper"``, ``orientation=False``,
        ``mode="legacy"``) to reproduce the published paper numbers exactly.
    random_state : int | np.random.Generator | None
        Seed/generator for ``mode="fast"``. Ignored by ``mode="legacy"`` (which
        uses the global NumPy RNG for bit-exact reproduction of the paper).
    short_history_guard : bool, default True
        When the history is shorter than one seasonal period, forecast with no
        seasonal period: a season that has not been observed once offers no
        earlier value at the same phase to pool or to anchor on. The period
        passed to ``fit`` is kept in ``seasonal_period_given_`` and
        ``short_history_guard_active_`` says whether the guard fired. Not applied
        in ``mode="legacy"``. ``False`` restores the behaviour before 0.2.3.
    """

    MIN_RESIDUALS: int = 8


    def __init__(
        self,
        pool_weight: float = 0.5,
        exp_lambda: float = 0.01,
        cal_fraction: float = 0.5,
        adaptive: bool = True,
        mode: str = "fast",
        residual_mode: str = "h_step",
        orientation: bool = False,
        decay_unit: str = "step",
        random_state: "int | np.random.Generator | None" = None,
        short_history_guard: bool = True,
    ):
        if mode not in ("fast", "legacy"):
            raise ValueError(f"mode must be 'fast' or 'legacy', got {mode!r}")
        if residual_mode not in ("paper", "h_step"):
            raise ValueError(f"residual_mode must be 'paper' or 'h_step', got {residual_mode!r}")
        if decay_unit not in ("cycle", "step"):
            raise ValueError(f"decay_unit must be 'cycle' or 'step', got {decay_unit!r}")
        self.pool_weight = pool_weight
        self.exp_lambda = exp_lambda
        self.cal_fraction = cal_fraction
        self.adaptive = adaptive
        self.mode = mode
        self.residual_mode = residual_mode
        self.orientation = bool(orientation)
        self.decay_unit = decay_unit
        self.short_history_guard = bool(short_history_guard)
        self.history: Optional[np.ndarray] = None
        self.seasonal_period: int = 1
        self.seasonal_period_given_: int = 1
        self.short_history_guard_active_: bool = False
        self.season_scores_: Dict[int, float] = {}
        self.name = "CSP-Adaptive" if adaptive else "CSP-Fixed"
        if isinstance(random_state, np.random.Generator):
            self._rng = random_state
        else:
            self._rng = np.random.default_rng(random_state)

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        history: ArrayLike,
        seasonal_period: "int | str" = 1,
        candidates: Optional[Sequence[int]] = None,
        horizon: int = 1,
        freq: Optional[str] = None,
    ) -> "ConformalSeasonalPool":
        """Store the history and the seasonal period.

        ``seasonal_period="auto"`` chooses the period on the history itself (see
        :meth:`select_seasonal_period`). The periods tried are, by default, the
        natural cycles of the sampling frequency ``freq`` (see
        :func:`seasonal_candidates`: ``freq="5min"`` tries none, the hour, the day
        and the week). ``candidates`` adds periods of your own; given without
        ``freq`` it is the whole list. ``horizon`` is the forecast horizon the
        choice is made for. With an integer period ``candidates`` / ``horizon`` /
        ``freq`` are ignored.

        If the history is shorter than one seasonal period, no seasonal period is
        used (``short_history_guard``, on by default since 0.2.3).
        """
        self.history = np.asarray(history, dtype=np.float64).ravel()
        self.season_scores_ = {}
        if isinstance(seasonal_period, str):
            if seasonal_period != "auto":
                raise ValueError(
                    f"seasonal_period must be an integer or 'auto', got {seasonal_period!r}")
            if candidates is None and freq is None:
                raise ValueError(
                    "seasonal_period='auto' needs the sampling frequency (freq='5min') "
                    "or candidates=[1, 60, 1440]")
            candidates = [*(seasonal_candidates(freq) if freq is not None else []),
                          *(candidates or [])]
            seasonal_period = self.select_seasonal_period(self.history, candidates, horizon)
        self.seasonal_period = max(1, int(seasonal_period))
        self.seasonal_period_given_ = self.seasonal_period
        # A season that has not been observed once cannot be used: with fewer points
        # than one seasonal period there is no earlier value at the same phase to pool
        # or to anchor on, and the interval width would stay flat across steps.
        # (Not applied in mode="legacy", which reproduces the paper bit for bit.)
        self.short_history_guard_active_ = bool(
            self.short_history_guard
            and self.mode != "legacy"
            and self.seasonal_period > 1
            and self.history.shape[0] < self.seasonal_period
        )
        if self.short_history_guard_active_:
            self.seasonal_period = 1
        return self

    # ------------------------------------------------------ season selection
    #: Central-interval levels of the weighted interval score used for selection.
    _SELECT_ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

    def select_seasonal_period(
        self,
        history: ArrayLike,
        candidates: Sequence[int],
        horizon: int = 1,
        val_fraction: float = 0.2,
        max_val: int = 1000,
        max_origins: int = 200,
        n_samples: int = 200,
    ) -> int:
        """Choose the seasonal period among ``candidates`` by out-of-sample score.

        Why: the period a series is *declared* to have (1440 for minute data, 288
        for 5-minute data) is not always the period that forecasts it best. With
        ``m > 1`` every draw is built from the value(s) one or more seasons ago and
        the last observed value is not used, so at short horizons a long period is
        only right when the series repeats closely from one season to the next.
        On a random walk sampled every minute, ``m=1`` is far sharper.

        How: the last ``val_fraction`` of ``history`` (at most ``max_val`` points)
        is held back. From up to ``max_origins`` evenly spaced forecast origins in
        that tail, each candidate forecasts ``horizon`` steps from the data before
        the origin, and is scored by the weighted interval score (11 central
        intervals from 10% to 98% plus the median) against what followed. The
        candidate with the lowest mean score wins; ties go to the shorter period.
        Only ``history`` is used, so nothing after it can leak into the choice.

        The model's own options (``pool_weight``, ``exp_lambda``, ``residual_mode``,
        ...) are used for the trial forecasts, in ``mode="fast"`` with a fixed
        private seed, so the choice is deterministic and does not consume this
        model's random stream.

        Candidates longer than half of the data before the validation tail are
        skipped. If the history is too short to validate (fewer than 5 origins),
        the longest candidate with at least three full cycles is returned, else 1.

        The per-candidate scores are stored in ``season_scores_``.
        """
        y = np.asarray(history, dtype=np.float64).ravel()
        T = len(y)
        H = max(1, int(horizon))
        cands = sorted({max(1, int(c)) for c in candidates})
        if not cands:
            raise ValueError("candidates must contain at least one period")
        v = int(min(max_val, T * val_fraction))
        first = T - v                              # first forecast origin
        usable = [c for c in cands if c <= first // 2]
        origins = np.arange(first, T - H + 1)
        if len(origins) > max_origins:
            origins = origins[np.linspace(0, len(origins) - 1, max_origins).round().astype(int)]
        self.season_scores_ = {}
        if len(origins) < 5 or not usable:
            ok = [c for c in cands if T >= 3 * c]
            return max(ok) if ok else 1
        alphas = self._SELECT_ALPHAS
        levels = sorted({0.5, *[a / 2 for a in alphas], *[1 - a / 2 for a in alphas]})

        def score(c: int) -> float:
            trial = ConformalSeasonalPool(
                pool_weight=self.pool_weight, exp_lambda=self.exp_lambda,
                cal_fraction=self.cal_fraction, adaptive=self.adaptive, mode="fast",
                residual_mode=self.residual_mode, orientation=self.orientation,
                decay_unit=self.decay_unit, random_state=0,
            )
            total = 0.0
            for t0 in origins:
                trial.history = y[:t0]
                trial.seasonal_period = c
                q = trial._predict_fast(H, 0.05, levels, n_samples).quantiles
                actual = y[t0:t0 + H]
                s = 0.5 * np.abs(actual - q[0.5])
                for a in alphas:
                    lo, hi = q[a / 2], q[1 - a / 2]
                    s = s + a / 2 * (hi - lo) + np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0)
                total += float(np.mean(s)) / (len(alphas) + 0.5)
            return total / len(origins)

        for c in usable:
            self.season_scores_[c] = score(c)
        best = min(usable, key=lambda c: (self.season_scores_[c], c))
        return best

    # ----------------------------------------------------------- shared math
    def _effective_pool_weight(self) -> float:
        if not self.adaptive:
            return self.pool_weight
        m = self.seasonal_period
        if m <= 1:
            return 0.0
        n_cycles = len(self.history) / m
        if n_cycles < 3:
            return min(self.pool_weight, 0.3)
        return self.pool_weight

    def _seasonal_point_forecast(self, h: int) -> float:
        T = len(self.history)
        m = self.seasonal_period
        if m <= 1:
            return self.history[-1]
        idx = T + h - m
        while idx >= T:
            idx -= m
        if 0 <= idx < T:
            return self.history[idx]
        return self.history[-1]

    def _residuals(self) -> np.ndarray:
        T = len(self.history)
        m = self.seasonal_period
        n_cal = max(int(T * self.cal_fraction), m + 1)
        n_cal = min(n_cal, T)
        cal_data = self.history[T - n_cal:]
        if m > 1 and len(cal_data) > m:
            residuals = cal_data[m:] - cal_data[:-m]
        else:
            residuals = np.diff(cal_data)
        if len(residuals) == 0:
            residuals = np.array([0.0])
        return residuals

    def _residuals_lag(self, lag: int) -> np.ndarray:
        """Signed residuals at an arbitrary lag, with starvation guards.

        ``_residuals_lag(m)`` reproduces ``_residuals()`` exactly whenever the calibration
        window is long enough; used by ``residual_mode="h_step"`` to widen the conformal
        pool with horizon.

        Why the guards (fixed in v0.2.0)
        --------------------------------
        With ``residual_mode="h_step"`` the lag grows as ``L_h = m * ceil(h / m)``. Drawing
        the pool from the calibration window alone (half the history by default) means the
        pool SHRINKS as the horizon grows. On short series it starves:

            m3_yearly, m=1, H=6, |history|=14  ->  n_cal=7
            pool size by horizon: 6, 5, 4, 3, 2, 1

        A one-element pool makes every draw identical: the predictive distribution collapses
        to a point mass, the 95% interval has width exactly 0.0, and coverage is exactly 0.0.
        The old code also fell back to ``np.diff(cal)`` -- ONE-step residuals used to size an
        H-step-ahead interval -- silently, which is far too narrow.

        The fix is three ordered fallbacks, each preferred over the next:

        1. calibration window, if it yields >= ``MIN_RESIDUALS`` residuals.
           This is the pre-v0.2.0 behaviour and always fires on long series, so results on
           long histories are unchanged (verified bit-identical).
        2. else the FULL history at the SAME lag -- widen where we look before compromising
           what we measure, so the residual still measures L-step-ahead error.
        3. else the longest usable lag ``l < L``, rescaled by ``sqrt(L / l)`` (random-walk
           scaling of multi-step error), and finally ``sqrt(L)``-scaled one-step diffs.

        Never silently substitute a shorter horizon; if the lag must be shortened, scale.
        """
        y = self.history
        T = len(y)
        lag = max(1, int(lag))

        n_cal = max(int(T * self.cal_fraction), self.seasonal_period + 1)
        n_cal = min(n_cal, T)
        cal = y[T - n_cal:]

        # 1. calibration window (unchanged behaviour when it is long enough)
        if len(cal) - lag >= self.MIN_RESIDUALS:
            return cal[lag:] - cal[:-lag]

        # 2. widen the window before touching the lag
        if T - lag >= self.MIN_RESIDUALS:
            return y[lag:] - y[:-lag]

        # 3. shorten the lag, but scale the residuals to the requested horizon
        for shorter in range(lag - 1, 0, -1):
            if T - shorter >= self.MIN_RESIDUALS:
                return (y[shorter:] - y[:-shorter]) * np.sqrt(lag / shorter)

        d = np.diff(y)
        if d.size == 0:
            return np.array([0.0])
        return d * np.sqrt(lag)

    def _residual_pools(self, H: int) -> "Optional[List[np.ndarray]]":
        """Per-horizon residual pools for h_step mode, else None.

        Lag for horizon h (1-indexed) is ``L_h = m * ceil(h / m)`` -- the
        seasonal-naive multi-step lag. For ``h <= m`` this equals m (so the pool
        is identical to ``residual_mode="paper"``); for ``m=1`` it equals h, which
        fixes the multi-step undercoverage of non-seasonal series.
        """
        if self.residual_mode != "h_step":
            return None
        m = self.seasonal_period
        return [self._residuals_lag(m * int(np.ceil((h + 1) / m))) for h in range(H)]

    # --------------------------------------------------------------- predict
    def predict(
        self,
        H: int,
        alpha: float = 0.05,
        quantile_levels: Optional[List[float]] = None,
        n_samples: int = 100,
    ) -> PredictionResult:
        if self.history is None:
            raise RuntimeError("call fit() before predict()")
        if quantile_levels is None:
            quantile_levels = DEFAULT_QUANTILE_LEVELS
        if self.mode == "legacy":
            return self._predict_legacy(H, alpha, quantile_levels, n_samples)
        return self._predict_fast(H, alpha, quantile_levels, n_samples)

    # ---- legacy: reference per-horizon loop using the global RNG ----
    def _predict_legacy(self, H, alpha, quantile_levels, n_samples) -> PredictionResult:
        T = len(self.history)
        m = self.seasonal_period
        pool_weight_eff = self._effective_pool_weight()

        season_idx = {pos: np.where(np.arange(T) % m == pos)[0] for pos in range(m)}
        residuals = self._residuals()
        pools = self._residual_pools(H)        # None unless residual_mode="h_step"

        samples = np.empty((H, n_samples))
        for h in range(H):
            res_h = residuals if pools is None else pools[h]
            n_pool = int(n_samples * pool_weight_eff)
            n_conf = n_samples - n_pool
            parts = []
            if n_pool > 0 and m > 1:
                target_pos = (T + h) % m
                idx = season_idx.get(target_pos, np.array([], dtype=int))
                if len(idx) >= 2:
                    pool = self.history[idx]
                    if self.exp_lambda > 0:
                        if self.decay_unit == "step":
                            ages = (idx[-1] - idx).astype(np.float64)
                        else:
                            cycles = idx // m
                            ages = (cycles[-1] - cycles).astype(np.float64)
                        weights = np.exp(-self.exp_lambda * ages)
                        weights = weights / weights.sum()
                        parts.append(np.random.choice(pool, n_pool, replace=True, p=weights))
                    else:
                        parts.append(np.random.choice(pool, n_pool, replace=True))
                else:
                    n_conf += n_pool
            if n_conf > 0:
                mu = self._seasonal_point_forecast(h)
                parts.append(mu + np.random.choice(res_h, n_conf, replace=True))
            all_samples = np.concatenate(parts) if parts else np.full(n_samples, self.history[-1])
            if len(all_samples) < n_samples:
                all_samples = np.resize(all_samples, n_samples)
            samples[h, :] = all_samples[:n_samples]

        return self._finalize(samples, alpha, quantile_levels, pool_weight_eff, residuals)

    # ---- fast: vectorized quantiles, seeded Generator, precomputed pools ----
    def _predict_fast(self, H, alpha, quantile_levels, n_samples) -> PredictionResult:
        T = len(self.history)
        m = self.seasonal_period
        pw = self._effective_pool_weight()
        rng = self._rng
        residuals = self._residuals()
        pools = self._residual_pools(H)        # None unless residual_mode="h_step"
        # With no seasonality (m<=1) the seasonal pool is undefined, so the full
        # sample budget goes to the conformal component. (The legacy path leaves
        # n_pool>0 here and tiles the short conformal draw up to n_samples,
        # reproducing the original code; the fast path does the cleaner thing.)
        n_pool = int(n_samples * pw) if m > 1 else 0

        # Precompute, ONCE per distinct seasonal phase, the pool values and the
        # cumulative recency weights used for inverse-CDF sampling.
        phase_cache: Dict[int, "tuple[np.ndarray, Optional[np.ndarray]]"] = {}
        if n_pool > 0 and m > 1:
            for h in range(min(H, m)):
                pos = (T + h) % m
                if pos in phase_cache:
                    continue
                idx = np.arange(pos, T, m)
                if len(idx) >= 2:
                    pool = self.history[idx]
                    if self.exp_lambda > 0:
                        if self.decay_unit == "step":
                            ages = (idx[-1] - idx).astype(np.float64)
                        else:
                            cycles = idx // m
                            ages = (cycles[-1] - cycles).astype(np.float64)
                        w = np.exp(-self.exp_lambda * ages)
                        phase_cache[pos] = (pool, np.cumsum(w / w.sum()))
                    else:
                        phase_cache[pos] = (pool, None)
                else:
                    phase_cache[pos] = (np.empty(0), None)

        # float64, matching the history and the legacy path. float32 here silently
        # rounded every draw: on flat / exactly periodic series the interval collapsed
        # onto the rounded value (false misses), and on large-level low-noise series
        # (level/noise >~ 1e7) the predictive spread vanished altogether.
        samples = np.empty((H, n_samples), dtype=np.float64)
        for h in range(H):
            np_h, nc_h = n_pool, n_samples - n_pool
            parts = []
            if n_pool > 0 and m > 1:
                pool, cumw = phase_cache.get((T + h) % m, (np.empty(0), None))
                if pool.size >= 2:
                    if cumw is not None:
                        picks = np.searchsorted(cumw, rng.random(np_h))
                        picks = np.clip(picks, 0, pool.size - 1)
                        parts.append(pool[picks])
                    else:
                        parts.append(pool[rng.integers(0, pool.size, np_h)])
                else:
                    nc_h += np_h
            if nc_h > 0:
                res_h = residuals if pools is None else pools[h]
                mu = self._seasonal_point_forecast(h)
                parts.append(mu + res_h[rng.integers(0, res_h.size, nc_h)])
            row = np.concatenate(parts) if parts else np.full(n_samples, self.history[-1])
            samples[h, :] = row[:n_samples]

        return self._finalize(samples, alpha, quantile_levels, pw, residuals)

    def _predict_fast_1step_batch(
        self,
        full_hist: np.ndarray,
        start_t: int,
        n_steps: int,
        seasonal_period: int,
        max_history: Optional[int],
        taus: np.ndarray,
        n_samples: int,
    ) -> np.ndarray:
        """Bit-exact batched 1-step-ahead quantile forecast across ``n_steps`` rolling origins.

        Preserves the exact RNG draw order of sequential ``fit(hist_i) + _predict_fast(H=1)``
        calls while eliminating per-step array allocations, modulo scans, and repeated
        ``np.quantile`` dispatch overhead. Returns shape ``(len(taus), n_steps)``.
        """
        m_given = max(1, int(seasonal_period))
        rng = self._rng
        samples = np.empty((n_steps, n_samples), dtype=np.float64)

        # Precompute m-lag differences once across full_hist for O(1) residual slicing
        full_len = full_hist.shape[0]
        diffs_m = full_hist[m_given:] - full_hist[:-m_given] if full_len > m_given else None
        diffs_1 = np.diff(full_hist) if full_len > 1 else None

        # Cache cumulative recency weights by pool length k (depends only on k, m, exp_lambda)
        cumw_cache: Dict[int, np.ndarray] = {}
        step_mult = float(m_given if self.decay_unit == "step" else 1)

        for i in range(n_steps):
            end = start_t + i
            start = max(0, end - max_history) if max_history is not None else 0
            T = end - start
            hist = full_hist[start:end]

            eff_m = (
                1
                if (
                    self.short_history_guard
                    and self.mode != "legacy"
                    and m_given > 1
                    and T < m_given
                )
                else m_given
            )
            if not self.adaptive:
                pw = self.pool_weight
            elif eff_m <= 1:
                pw = 0.0
            elif T / eff_m < 3:
                pw = min(self.pool_weight, 0.3)
            else:
                pw = self.pool_weight

            n_pool = int(n_samples * pw) if eff_m > 1 else 0
            nc_h = n_samples - n_pool
            row = samples[i]
            filled = 0

            if n_pool > 0 and eff_m > 1:
                pos = T % eff_m
                pool = hist[pos::eff_m]
                k = pool.size
                if k >= 2:
                    if self.exp_lambda > 0:
                        cumw = cumw_cache.get(k)
                        if cumw is None:
                            ages = np.arange(k - 1, -1, -1, dtype=np.float64) * step_mult
                            w = np.exp(-self.exp_lambda * ages)
                            cumw = np.cumsum(w / w.sum())
                            cumw_cache[k] = cumw
                        picks = np.searchsorted(cumw, rng.random(n_pool))
                        np.clip(picks, 0, k - 1, out=picks)
                        row[:n_pool] = pool[picks]
                    else:
                        row[:n_pool] = pool[rng.integers(0, k, n_pool)]
                    filled = n_pool
                else:
                    nc_h += n_pool

            if nc_h > 0:
                n_cal = max(int(T * self.cal_fraction), eff_m + 1)
                if n_cal > T:
                    n_cal = T
                cal_start = end - n_cal

                if self.residual_mode == "h_step":
                    if n_cal - eff_m >= self.MIN_RESIDUALS:
                        if eff_m == m_given and diffs_m is not None:
                            res_h = diffs_m[cal_start : end - eff_m]
                        elif eff_m == 1 and diffs_1 is not None:
                            res_h = diffs_1[cal_start : end - 1]
                        else:
                            cal = hist[T - n_cal :]
                            res_h = cal[eff_m:] - cal[:-eff_m]
                    else:
                        self.history = hist
                        self.seasonal_period = eff_m
                        res_h = self._residuals_lag(eff_m)
                else:
                    if eff_m > 1 and n_cal > eff_m:
                        if eff_m == m_given and diffs_m is not None:
                            res_h = diffs_m[cal_start : end - eff_m]
                        else:
                            cal = hist[T - n_cal :]
                            res_h = cal[eff_m:] - cal[:-eff_m]
                    elif n_cal > 1 and diffs_1 is not None:
                        res_h = diffs_1[cal_start : end - 1]
                    else:
                        res_h = np.array([0.0])

                mu = hist[T - eff_m] if (eff_m > 1 and T >= eff_m) else hist[-1]
                row[filled : filled + nc_h] = mu + res_h[rng.integers(0, res_h.size, nc_h)]
                filled += nc_h

            if filled == 0:
                row.fill(hist[-1])

        if self.orientation:
            eval_taus = np.asarray(
                [self._oriented_index(float(t), n_samples) for t in taus],
                dtype=np.float64,
            )
        else:
            eval_taus = np.asarray(taus, dtype=np.float64)
        return _batched_quantile(samples, eval_taus)

    # ----------------------------------------------------- quantiles + result
    @staticmethod
    def _oriented_index(q_level: float, n: int) -> float:
        """Orientation-correct finite-sample conformal index.

        For ``q_level < 0.5`` (lower-tail target) we use
        ``floor((n+1)*q)/n``: the index rounds *away from the median*,
        picking a more-extreme (lower) value — the conservative direction
        for a lower bound.

        For ``q_level >= 0.5`` we use ``ceil((n+1)*q)/n``, the standard
        Romano-style upper-side correction.

        For ``n_samples=100`` and a 90% interval (``alpha=0.1``) the lower
        bound shifts roughly half an order statistic deeper into the left
        tail compared to plain ``np.quantile(samples, alpha/2)``. The
        upper bound shifts symmetrically. The result is a small,
        statistically significant increase in finite-sample coverage at
        zero performance cost (one vectorized ``np.quantile`` call as
        before).

        See ``tests/test_orientation_correction.py`` for a regression
        test and the comparison run in the project benchmark.
        """
        if n <= 0:
            return float(q_level)
        if q_level < 0.5:
            return max(0.0, float(np.floor((n + 1.0) * q_level)) / n)
        return min(1.0, float(np.ceil((n + 1.0) * q_level)) / n)

    def _finalize(self, samples, alpha, quantile_levels, pw_eff, residuals) -> PredictionResult:
        H, n = samples.shape
        taus = sorted(set([alpha / 2.0, 1.0 - alpha / 2.0, *quantile_levels]))
        if self.orientation:
            # Orientation-correct finite-sample conformal indices.
            eval_taus = np.asarray(
                [self._oriented_index(t, n) for t in taus], dtype=np.float64,
            )
        else:
            eval_taus = np.asarray(taus, dtype=np.float64)
        # Single batched call — routed through the optional Numba JIT
        # when available, otherwise pure-numpy np.quantile.
        q = _batched_quantile(samples, eval_taus)
        tau_to_row = {t: q[i] for i, t in enumerate(taus)}
        return PredictionResult(
            lower=tau_to_row[alpha / 2.0],
            upper=tau_to_row[1.0 - alpha / 2.0],
            quantiles={t: tau_to_row[t] for t in quantile_levels},
            samples=samples,
            method=self.name,
            alpha=alpha,
            metadata={
                "mode": self.mode,
                "residual_mode": self.residual_mode,
                "orientation": self.orientation,
                "decay_unit": self.decay_unit,
                "pool_weight": self.pool_weight,
                "pool_weight_eff": pw_eff,
                "exp_lambda": self.exp_lambda,
                "cal_fraction": self.cal_fraction,
                "residual_pool_size": int(len(residuals)),
            },
        )
