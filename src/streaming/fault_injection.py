"""Controlled failure-injection stress tests for telemetry anomaly detection resilience.

All injected scenarios are explicitly synthetic perturbations on archived telemetry used ONLY to
test detector stability and data-quality handling — never reported as natural NASA anomalies.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import VALUE_COL, load_channel
from src.models.causal_threshold import causal_adaptive_hysteresis
from src.models.persistence import load_bundle
from src.streaming.engine import StreamingConfig, StreamingMonitor, sanitize_telemetry_series


def inject_dropout(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    """Set telemetry values in ``[start, start + length)`` to NaN."""
    out = np.array(arr, dtype=np.float64, copy=True)
    end = min(len(out), start + length)
    if out.ndim == 2:
        out[start:end, VALUE_COL] = np.nan
    else:
        out[start:end] = np.nan
    return out


def inject_noise_burst(arr: np.ndarray, start: int, length: int, sigma: float = 0.5, seed: int = 0) -> np.ndarray:
    """Add zero-mean Gaussian noise burst to ``[start, start + length)``."""
    rng = np.random.default_rng(seed)
    out = np.array(arr, dtype=np.float64, copy=True)
    end = min(len(out), start + length)
    noise = rng.normal(0.0, sigma, size=end - start)
    if out.ndim == 2:
        out[start:end, VALUE_COL] += noise
    else:
        out[start:end] += noise
    return out


def inject_step_drift(arr: np.ndarray, start: int, magnitude: float = 0.8) -> np.ndarray:
    """Add a persistent step offset starting at ``start``."""
    out = np.array(arr, dtype=np.float64, copy=True)
    if out.ndim == 2:
        out[start:, VALUE_COL] += magnitude
    else:
        out[start:] += magnitude
    return out


def inject_flatline(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    """Freeze telemetry at its value right before ``start`` for ``length`` samples (stuck sensor)."""
    out = np.array(arr, dtype=np.float64, copy=True)
    end = min(len(out), start + length)
    if start > 0 and start < len(out):
        if out.ndim == 2:
            out[start:end, VALUE_COL] = out[start - 1, VALUE_COL]
        else:
            out[start:end] = out[start - 1]
    return out


def run_resilience_suite(
    raw_dir: Path,
    models_dir: Path,
    method: str,
    channels: list[str],
    out_dir: Path | None = None,
    causal_cfg: dict | None = None,
) -> dict:
    """Evaluate detector stability & data-quality detection under controlled fault injection."""
    scenarios = [
        ("dropout_10", lambda a, s: inject_dropout(a, s, 10), "dropout"),
        ("dropout_50", lambda a, s: inject_dropout(a, s, 50), "dropout"),
        ("noise_0.5", lambda a, s: inject_noise_burst(a, s, 120, sigma=0.5, seed=42), "noise"),
        ("noise_2.0", lambda a, s: inject_noise_burst(a, s, 120, sigma=2.0, seed=42), "noise"),
        ("step_drift_0.8", lambda a, s: inject_step_drift(a, s, magnitude=0.8), "drift"),
        ("flatline_150", lambda a, s: inject_flatline(a, s, 150), "flatline"),
    ]
    rows = []
    for chan in channels:
        bundle = load_bundle(models_dir, method, chan)
        raw = load_channel(raw_dir, chan, "test")
        inj_start = max(bundle.detector.warmup + 400, len(raw) // 2)
        if inj_start + 250 >= len(raw):
            continue
        # Nominal baseline on unmodified signal
        base_scores = bundle.detector.score(bundle.scaler.transform(raw)) * bundle.scaler.std
        base_pred, base_thr = causal_adaptive_hysteresis(base_scores, raw[:, VALUE_COL], cfg=causal_cfg)
        for name, fn, kind in scenarios:
            corrupted = fn(raw, inj_start)
            clean_v, qflags, _ = sanitize_telemetry_series(
                corrupted[:, VALUE_COL],
                max_impute_steps=20,
                flatline_limit=100,
                out_of_range_limit=1.5,
                is_constant_channel=bundle.scaler.constant,
            )
            arr_clean = corrupted.copy()
            arr_clean[:, VALUE_COL] = clean_v
            sc_raw = bundle.detector.score(bundle.scaler.transform(arr_clean)) * bundle.scaler.std
            # Compute causal thresholds on cleaned scores
            _, thr = causal_adaptive_hysteresis(sc_raw, clean_v, cfg=causal_cfg)
            mon = StreamingMonitor(
                chan_id=chan,
                cfg=StreamingConfig(
                    max_impute_steps=20,
                    flatline_limit=100,
                    out_of_range_limit=1.5,
                    is_constant_channel=bundle.scaler.constant,
                    suppress_stale_alerts=True,
                ),
            )
            df, incs, summ = mon.run_arrays(corrupted[:, VALUE_COL], sc_raw, thr)
            end_w = min(len(raw), inj_start + 250)
            detected_in_window = bool(df["is_anomaly"].to_numpy()[inj_start:end_w].any())
            quality_caught = any(f != "ok" for f in qflags[inj_start:end_w])
            base_in_window = bool(base_pred[inj_start:end_w].any())
            rows.append(
                {
                    "chan_id": chan,
                    "method": method,
                    "scenario": name,
                    "kind": kind,
                    "injection_start": int(inj_start),
                    "baseline_flagged": base_in_window,
                    "detected_as_anomaly": detected_in_window,
                    "quality_flag_raised": quality_caught,
                    "suppressed_stale_alerts": int(summ["suppressed_stale_alerts"]),
                    "total_incidents": int(summ["n_incidents"]),
                    "imputed_steps": int(summ["quality_counts"].get("imputed", 0)),
                    "stale_steps": int(summ["quality_counts"].get("stale_dropout", 0)),
                    "flatline_steps": int(summ["quality_counts"].get("flatline_sensor", 0)),
                    "out_of_range_steps": int(summ["quality_counts"].get("out_of_range", 0)),
                    "crashed": False,
                }
            )
    df_out = pd.DataFrame(rows)
    summary_by_scenario = []
    if not df_out.empty:
        for scen, g in df_out.groupby("scenario", sort=False):
            summary_by_scenario.append(
                {
                    "scenario": scen,
                    "kind": str(g["kind"].iloc[0]),
                    "n_channels": int(len(g)),
                    "anomaly_detection_rate": float(g["detected_as_anomaly"].mean()),
                    "quality_flag_rate": float(g["quality_flag_raised"].mean()),
                    "avg_suppressed_stale": float(g["suppressed_stale_alerts"].mean()),
                    "crash_count": int(g["crashed"].sum()),
                }
            )
    result = {"method": method, "channels": channels, "summary": summary_by_scenario, "details": rows}
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_dir / "resilience.csv", index=False)
        (out_dir / "resilience.json").write_text(json.dumps(result, indent=2))
    return result
