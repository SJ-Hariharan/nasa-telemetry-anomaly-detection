"""Strictly causal online decision engines (ZERO future lookahead, ZERO backward dilation).

Provides three decision rules sharing the exact same O(1) hysteresis state machine:
1. ``causal_adaptive_hysteresis``: trailing robust Median + k * IQR_sigma with relative/absolute
   value-scale floors and online confirm/cooldown hysteresis.
2. ``causal_evt_dspot``: Drift-Adapted Peaks-Over-Threshold Extreme Value Theory (Siffer et al.,
   KDD 2017) initialized from validation residuals (zero test-label leakage) + online hysteresis.
3. ``static_matched_hysteresis``: validation-quantile threshold (Q_0.995) with causal persistence
   and cooldown matching Telemanom's 2*error_buffer merge horizon — without backward dilation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import genpareto


@dataclass(frozen=True)
class CausalAdaptiveConfig:
    window: int = 1500
    warmup_init: int = 200
    k: float = 5.0
    min_relative: float = 0.05
    min_error: float = 0.05
    confirm: int = 15
    cooldown: int = 100
    release_ratio: float = 0.7
    sigma_floor: float = 1e-4

    @classmethod
    def from_dict(cls, d: dict | None) -> "CausalAdaptiveConfig":
        d = dict(d or {})
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CausalEVTConfig:
    q: float = 1e-4
    level: float = 0.95
    window: int = 500
    warmup_init: int = 50
    min_relative: float = 0.05
    min_error: float = 0.05
    confirm: int = 10
    cooldown: int = 100
    release_ratio: float = 0.7
    max_z: float = 10.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "CausalEVTConfig":
        d = dict(d or {})
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def to_dict(self) -> dict:
        return asdict(self)


class CausalHysteresisMachine:
    """O(1) per-step online alert state machine with zero lookahead.

    Enters alert after ``confirm`` consecutive samples with ``score > threshold``.
    Exits alert after ``cooldown`` consecutive samples with ``score <= release_ratio * threshold``.
    """

    def __init__(self, confirm: int = 15, cooldown: int = 100, release_ratio: float = 0.7):
        self.confirm = max(1, int(confirm))
        self.cooldown = max(1, int(cooldown))
        self.release_ratio = float(release_ratio)
        self.in_alert = False
        self.consec_high = 0
        self.consec_low = 0

    def step(self, score: float, threshold: float) -> int:
        if not np.isfinite(score) or not np.isfinite(threshold):
            return 1 if self.in_alert else 0
        if not self.in_alert:
            if score > threshold:
                self.consec_high += 1
                if self.consec_high >= self.confirm:
                    self.in_alert = True
                    self.consec_low = 0
                    return 1
            else:
                self.consec_high = 0
            return 0
        # Already in alert
        if score <= self.release_ratio * threshold:
            self.consec_low += 1
            if self.consec_low >= self.cooldown:
                self.in_alert = False
                self.consec_high = 0
                return 0
        else:
            self.consec_low = 0
        return 1

    def run(self, scores: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
        n = len(scores)
        pred = np.zeros(n, dtype=np.int8)
        for i in range(n):
            pred[i] = self.step(float(scores[i]), float(thresholds[i]))
        return pred


def _trailing_value_range(values: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Strictly causal trailing 95th-5th percentile range of ``values[t-W..t-1]``."""
    v = pd.Series(np.asarray(values, dtype=np.float64)).shift(1)
    q95 = v.rolling(window, min_periods=min_periods).quantile(0.95)
    q05 = v.rolling(window, min_periods=min_periods).quantile(0.05)
    return np.nan_to_num((q95 - q05).to_numpy(dtype=np.float64), nan=0.0)


def causal_adaptive_hysteresis(
    scores: np.ndarray,
    values: np.ndarray,
    cfg: CausalAdaptiveConfig | dict | None = None,
    use_value_floors: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal robust-IQR adaptive threshold + online hysteresis.

    Returns ``(predictions, thresholds)``. Decision at ``t`` depends exclusively on
    ``scores[0..t]`` and ``values[0..t-1]`` (zero future lookahead, immediate release).
    """
    c = cfg if isinstance(cfg, CausalAdaptiveConfig) else CausalAdaptiveConfig.from_dict(cfg)
    s = np.asarray(scores, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if s.shape != v.shape:
        raise ValueError(f"scores {s.shape} and values {v.shape} must be aligned")
    n = s.size
    pred = np.zeros(n, dtype=np.int8)
    thr = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or not np.isfinite(s).any():
        return pred, thr

    past_s = pd.Series(s).shift(1)
    roll = past_s.rolling(c.window, min_periods=c.warmup_init)
    med = roll.median().to_numpy(dtype=np.float64)
    q75 = roll.quantile(0.75).to_numpy(dtype=np.float64)
    q25 = roll.quantile(0.25).to_numpy(dtype=np.float64)
    sigma = np.maximum((q75 - q25) / 1.349, c.sigma_floor)
    raw_thr = med + c.k * sigma

    if use_value_floors:
        v_ir = _trailing_value_range(v, c.window, c.warmup_init)
        thr = np.where(
            np.isfinite(raw_thr),
            np.maximum(raw_thr, np.maximum(c.min_relative * v_ir, c.min_error)),
            np.nan,
        )
    else:
        thr = raw_thr

    fsm = CausalHysteresisMachine(c.confirm, c.cooldown, c.release_ratio)
    pred = fsm.run(s, thr)
    return pred, thr


def fit_evt_margin(
    val_scores: np.ndarray | None,
    q: float = 1e-4,
    level: float = 0.95,
    min_error: float = 0.05,
    max_z: float = 10.0,
) -> float:
    """Fit Extreme Value Theory (GPD) excess margin ``z_q`` from validation residuals only."""
    if val_scores is None:
        return float(max(min_error, 0.1))
    v = np.asarray(val_scores, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 30:
        return float(max(min_error, 0.1))
    v_res = v - float(np.median(v))
    t_init = float(np.quantile(v_res, level))
    peaks = v_res[v_res > t_init] - t_init
    if peaks.size >= 5 and float(np.std(peaks)) > 1e-8:
        try:
            gamma, _, sigma = genpareto.fit(peaks, floc=0.0)
            gamma = float(np.clip(gamma, -0.4, 0.4))
            nt, N = float(peaks.size), float(v_res.size)
            ratio = max(q * N / nt, 1e-12)
            if abs(gamma) > 1e-4:
                z_q = t_init + (float(sigma) / gamma) * ((ratio ** (-gamma)) - 1.0)
            else:
                z_q = t_init - float(sigma) * float(np.log(ratio))
            if not np.isfinite(z_q):
                z_q = float(np.quantile(v_res, 0.995)) * 2.0
        except Exception:
            z_q = float(np.quantile(v_res, 0.995)) * 2.0
    else:
        z_q = max(float(np.quantile(v_res, 0.995)) * 2.0, min_error)
    return float(np.clip(z_q, min_error, max_z))


def causal_evt_dspot(
    val_scores: np.ndarray | None,
    test_scores: np.ndarray,
    values: np.ndarray,
    cfg: CausalEVTConfig | dict | None = None,
    use_value_floors: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-margin drift-baseline POT/EVT threshold (inspired by Siffer et al., KDD 2017) + hysteresis.

    Fits the Generalized Pareto Distribution excess margin ``z_q`` ONCE on ``val_scores`` (never
    test labels or future test points) and adds it to a strictly causal rolling median drift
    baseline ``M_t = median(test_scores[t-W..t-1])``. Does NOT perform online GPD refitting.
    """
    c = cfg if isinstance(cfg, CausalEVTConfig) else CausalEVTConfig.from_dict(cfg)
    s = np.asarray(test_scores, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if s.shape != v.shape:
        raise ValueError(f"scores {s.shape} and values {v.shape} must be aligned")
    n = s.size
    pred = np.zeros(n, dtype=np.int8)
    thr = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or not np.isfinite(s).any():
        return pred, thr

    z_q = fit_evt_margin(val_scores, q=c.q, level=c.level, min_error=c.min_error if use_value_floors else 1e-4, max_z=c.max_z)
    roll_med = pd.Series(s).shift(1).rolling(c.window, min_periods=c.warmup_init).median().to_numpy(dtype=np.float64)
    raw_thr = roll_med + z_q
    if use_value_floors:
        v_ir = _trailing_value_range(v, c.window, c.warmup_init)
        thr = np.where(
            np.isfinite(raw_thr),
            np.maximum(raw_thr, np.maximum(c.min_relative * v_ir, c.min_error)),
            np.nan,
        )
    else:
        thr = raw_thr

    fsm = CausalHysteresisMachine(c.confirm, c.cooldown, c.release_ratio)
    pred = fsm.run(s, thr)
    return pred, thr


def static_matched_hysteresis(
    scores: np.ndarray,
    threshold: float,
    confirm: int = 5,
    cooldown: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Validation-calibrated static threshold with causal persistence and cooldown.

    Matches Telemanom's 2*error_buffer (200-sample) merge horizon WITHOUT backward dilation,
    so comparisons against dynamic thresholding do not suffer from run-fragmentation artefacts.
    """
    s = np.asarray(scores, dtype=np.float64)
    thr = np.full(s.shape, float(threshold), dtype=np.float64)
    fsm = CausalHysteresisMachine(confirm=confirm, cooldown=cooldown, release_ratio=1.0)
    pred = fsm.run(s, thr)
    return pred, thr
