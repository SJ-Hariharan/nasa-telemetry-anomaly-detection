"""Strictly causal online streaming telemetry monitor with data-quality and drift tracking.

Processes archived or incoming telemetry samples sequentially with:
- Zero future lookahead (alert decision at step ``t`` uses observations ``<= t`` only)
- Missing-data / ``NaN`` / ``inf`` forward-fill imputation up to ``max_impute_steps``
- Stale-dropout suppression (avoids turning prolonged telemetry loss into false fault alerts)
- Stuck-sensor (flatline) detection on non-constant channels
- Out-of-range telemetry warnings
- Rolling KS score-drift monitoring against training validation scores
- Contiguous alert grouping into severity-ranked ``Incident`` objects
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.models.causal_threshold import CausalHysteresisMachine


@dataclass(frozen=True)
class StreamingConfig:
    max_impute_steps: int = 20
    flatline_limit: int = 100
    out_of_range_limit: float = 1.5
    drift_window: int = 500
    drift_check_interval: int = 100
    drift_ks_threshold: float = 0.35
    is_constant_channel: bool = False
    suppress_stale_alerts: bool = True
    confirm: int = 15
    cooldown: int = 100
    release_ratio: float = 0.7


@dataclass
class Incident:
    incident_id: str
    chan_id: str
    start: int
    end: int
    raised_at: int
    duration: int
    peak_score: float
    peak_ratio: float
    severity: str
    data_quality_notes: list[str] = field(default_factory=list)
    active: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def classify_severity(peak_ratio: float, duration: int) -> str:
    """Deterministic operational severity from peak score/threshold ratio and alert duration."""
    if not np.isfinite(peak_ratio):
        return "low"
    if peak_ratio >= 5.0 or (peak_ratio >= 3.0 and duration >= 100):
        return "critical"
    if peak_ratio >= 2.5 or (peak_ratio >= 1.8 and duration >= 60):
        return "high"
    if peak_ratio >= 1.5 or duration >= 30:
        return "medium"
    return "low"


def sanitize_telemetry_series(
    values: np.ndarray,
    max_impute_steps: int = 20,
    flatline_limit: int = 100,
    out_of_range_limit: float = 1.5,
    is_constant_channel: bool = False,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Strictly causal sample-by-sample sanitization of a telemetry value stream.

    Returns ``(clean_values, quality_flags, stale_steps)`` where ``clean_values`` has no
    non-finite entries (leading NaNs replaced with 0.0 until first valid sample arrives).
    """
    raw = np.asarray(values, dtype=np.float64)
    n = raw.size
    clean = np.empty(n, dtype=np.float64)
    flags: list[str] = []
    stale = np.zeros(n, dtype=np.int32)

    last_valid: float | None = None
    missing_run = 0
    flat_run = 0
    prev_clean: float | None = None

    for i in range(n):
        v = float(raw[i])
        if np.isfinite(v):
            last_valid = v
            missing_run = 0
            clean[i] = v
            if prev_clean is not None and abs(v - prev_clean) == 0.0:
                flat_run += 1
            else:
                flat_run = 0
            prev_clean = v
            if abs(v) > out_of_range_limit:
                flags.append("out_of_range")
            elif not is_constant_channel and flat_run >= flatline_limit:
                flags.append("flatline_sensor")
            else:
                flags.append("ok")
        else:
            missing_run += 1
            stale[i] = missing_run
            clean[i] = last_valid if last_valid is not None else 0.0
            prev_clean = clean[i]
            if missing_run <= max_impute_steps and last_valid is not None:
                flags.append("imputed")
            else:
                flags.append("stale_dropout")
    return clean, flags, stale


class StreamingMonitor:
    """Strictly causal online monitor tracking alerts, incidents, data quality, and score drift."""

    def __init__(
        self,
        chan_id: str = "X-0",
        cfg: StreamingConfig | None = None,
        val_scores: np.ndarray | None = None,
        use_precomputed_preds: bool = False,
    ):
        self.chan_id = chan_id
        self.cfg = cfg or StreamingConfig()
        self.use_precomputed_preds = bool(use_precomputed_preds)
        self.ref_scores: np.ndarray | None = None
        if val_scores is not None:
            vs = np.asarray(val_scores, dtype=np.float64)
            vs = vs[np.isfinite(vs)]
            if vs.size >= 20:
                self.ref_scores = vs

        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.last_valid: float | None = None
        self.prev_clean: float | None = None
        self.missing_run = 0
        self.flat_run = 0
        self.fsm = CausalHysteresisMachine(
            confirm=self.cfg.confirm,
            cooldown=self.cfg.cooldown,
            release_ratio=self.cfg.release_ratio,
        )
        self.score_buf: deque[float] = deque(maxlen=self.cfg.drift_window)
        self.last_ks = np.nan
        self.incidents: list[Incident] = []
        self._active_inc: Incident | None = None
        self._quality_counts: dict[str, int] = {
            "ok": 0,
            "imputed": 0,
            "stale_dropout": 0,
            "flatline_sensor": 0,
            "out_of_range": 0,
        }
        self._suppressed_count = 0

    def step(
        self,
        raw_value: float,
        score: float,
        threshold: float,
        pred_override: int | None = None,
    ) -> dict:
        """Process a single timestep ``t`` strictly causally."""
        i = self.t
        self.t += 1
        rv = float(raw_value)
        if np.isfinite(rv):
            self.last_valid = rv
            self.missing_run = 0
            cv = rv
            if self.prev_clean is not None and abs(cv - self.prev_clean) == 0.0:
                self.flat_run += 1
            else:
                self.flat_run = 0
            self.prev_clean = cv
            if abs(cv) > self.cfg.out_of_range_limit:
                qflag = "out_of_range"
            elif not self.cfg.is_constant_channel and self.flat_run >= self.cfg.flatline_limit:
                qflag = "flatline_sensor"
            else:
                qflag = "ok"
        else:
            self.missing_run += 1
            cv = self.last_valid if self.last_valid is not None else 0.0
            self.prev_clean = cv
            if self.missing_run <= self.cfg.max_impute_steps and self.last_valid is not None:
                qflag = "imputed"
            else:
                qflag = "stale_dropout"
        self._quality_counts[qflag] = self._quality_counts.get(qflag, 0) + 1

        sc = float(score)
        th = float(threshold)
        if np.isfinite(sc):
            self.score_buf.append(sc)

        if self.ref_scores is not None and len(self.score_buf) >= 100 and (i % self.cfg.drift_check_interval == 0):
            self.last_ks = float(ks_2samp(self.ref_scores, np.fromiter(self.score_buf, dtype=np.float64)).statistic)
        drift_alert = bool(np.isfinite(self.last_ks) and self.last_ks >= self.cfg.drift_ks_threshold)

        # Compute causal alert decision; skip advancing FSM during stale_dropout so imputed data
        # cannot poison post-dropout hysteresis state (audit finding M4).
        if self.cfg.suppress_stale_alerts and qflag == "stale_dropout":
            is_anom = 0
            if (pred_override is not None and bool(pred_override)) or (
                np.isfinite(sc) and np.isfinite(th) and sc > th
            ):
                self._suppressed_count += 1
        elif pred_override is not None:
            is_anom = int(bool(pred_override))
        else:
            is_anom = self.fsm.step(sc, th)

        ratio = float(sc / th) if (np.isfinite(sc) and np.isfinite(th) and th > 0) else np.nan
        # Incident lifecycle management
        if is_anom == 1:
            if self._active_inc is None:
                inc_id = f"{self.chan_id}-INC-{len(self.incidents) + 1:03d}"
                notes = [qflag] if qflag != "ok" else []
                self._active_inc = Incident(
                    incident_id=inc_id,
                    chan_id=self.chan_id,
                    start=i,
                    end=i,
                    raised_at=i,
                    duration=1,
                    peak_score=sc if np.isfinite(sc) else 0.0,
                    peak_ratio=ratio if np.isfinite(ratio) else 0.0,
                    severity=classify_severity(ratio if np.isfinite(ratio) else 1.0, 1),
                    data_quality_notes=notes,
                    active=True,
                )
                self.incidents.append(self._active_inc)
            else:
                inc = self._active_inc
                inc.end = i
                inc.duration = inc.end - inc.start + 1
                if np.isfinite(sc) and sc > inc.peak_score:
                    inc.peak_score = sc
                if np.isfinite(ratio) and ratio > inc.peak_ratio:
                    inc.peak_ratio = ratio
                if qflag != "ok" and qflag not in inc.data_quality_notes:
                    inc.data_quality_notes.append(qflag)
                inc.severity = classify_severity(inc.peak_ratio, inc.duration)
        else:
            if self._active_inc is not None:
                self._active_inc.active = False
                self._active_inc = None

        return {
            "timestep": i,
            "raw_value": rv,
            "value": cv,
            "score": sc,
            "threshold": th,
            "is_anomaly": is_anom,
            "quality_flag": qflag,
            "stale_steps": self.missing_run,
            "drift_ks": self.last_ks,
            "drift_alert": drift_alert,
        }

    def run_arrays(
        self,
        values: np.ndarray,
        scores: np.ndarray,
        thresholds: np.ndarray,
        preds: np.ndarray | None = None,
    ) -> tuple[pd.DataFrame, list[Incident], dict]:
        """Feed aligned arrays sample-by-sample through the online monitor."""
        self.reset()
        n = len(values)
        rows = []
        for i in range(n):
            ov = int(preds[i]) if (preds is not None and self.use_precomputed_preds) else None
            rows.append(self.step(float(values[i]), float(scores[i]), float(thresholds[i]), pred_override=ov))
        df = pd.DataFrame(rows)
        summary = {
            "chan_id": self.chan_id,
            "n_samples": n,
            "n_flagged_samples": int(df["is_anomaly"].sum()) if n else 0,
            "n_incidents": len(self.incidents),
            "quality_counts": dict(self._quality_counts),
            "suppressed_stale_alerts": int(self._suppressed_count),
            "max_drift_ks": float(np.nanmax(df["drift_ks"])) if (n and np.isfinite(df["drift_ks"]).any()) else None,
            "n_drift_alert_steps": int(df["drift_alert"].sum()) if n else 0,
        }
        return df, list(self.incidents), summary
