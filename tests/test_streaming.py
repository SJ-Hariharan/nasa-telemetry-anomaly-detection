"""Tests for strictly causal StreamingMonitor, grounded attribution, fault injection, and NaN handling."""
import json

import numpy as np
import pandas as pd
import pytest

from src.inference.predict import frame_to_array
from src.models.causal_threshold import CausalAdaptiveConfig, causal_adaptive_hysteresis
from src.models.classical import ARXRidgeDetector
from src.streaming.attribution import (
    DISCLAIMER,
    explain_incident,
    render_incident_json,
    render_incident_markdown,
)
from src.streaming.engine import StreamingConfig, StreamingMonitor, sanitize_telemetry_series
from src.streaming.fault_injection import (
    inject_dropout,
    inject_flatline,
    inject_noise_burst,
    inject_step_drift,
)


def test_streaming_monitor_matches_batch_causal_exact():
    rng = np.random.default_rng(0)
    n = 1000
    values = 0.4 * np.sin(np.arange(n) / 30.0)
    scores = np.abs(0.03 * rng.standard_normal(n))
    scores[600:650] += 1.2
    cfg = CausalAdaptiveConfig(window=300, warmup_init=50, confirm=10, cooldown=50)
    batch_pred, thr = causal_adaptive_hysteresis(scores, values, cfg)

    mon = StreamingMonitor(
        chan_id="P-1",
        cfg=StreamingConfig(confirm=10, cooldown=50, release_ratio=0.7),
        val_scores=scores[:300],
    )
    df, incs, summ = mon.run_arrays(values, scores, thr)
    np.testing.assert_array_equal(df["is_anomaly"].to_numpy(), batch_pred)
    assert summ["n_incidents"] == len(incs) >= 1
    assert incs[0].severity in ("low", "medium", "high", "critical")
    assert incs[0].raised_at == incs[0].start


def test_missing_data_imputation_and_stale_suppression():
    n = 300
    vals = np.linspace(0.0, 1.0, n)
    vals[50:55] = np.nan   # short 5-step dropout -> imputed
    vals[100:140] = np.nan # long 40-step dropout -> imputed then stale_dropout!
    clean, flags, stale = sanitize_telemetry_series(vals, max_impute_steps=10)
    assert np.isfinite(clean).all()
    assert all(f == "imputed" for f in flags[50:55])
    assert all(f == "imputed" for f in flags[100:110])
    assert all(f == "stale_dropout" for f in flags[110:140])
    assert stale[139] == 40

    # StreamingMonitor suppresses stale alerts when configured AND does not poison FSM state
    sc = np.full(n, 2.0)
    th = np.full(n, 0.5)
    mon = StreamingMonitor(chan_id="T-1", cfg=StreamingConfig(max_impute_steps=10, confirm=5, suppress_stale_alerts=True))
    df, _, summ = mon.run_arrays(vals, sc, th)
    assert df["is_anomaly"].to_numpy()[110:140].sum() == 0
    assert summ["suppressed_stale_alerts"] == 30

    # Specifically verify post-dropout recovery when dropout starts cleanly while NOT in alert
    vals2 = np.zeros(200)
    vals2[20:60] = np.nan
    sc2 = np.full(200, 0.1)
    sc2[30:60] = 5.0  # spikes during stale dropout
    th2 = np.full(200, 0.5)
    mon2 = StreamingMonitor(chan_id="T-2", cfg=StreamingConfig(max_impute_steps=5, confirm=3, cooldown=50, suppress_stale_alerts=True))
    df2, _, _ = mon2.run_arrays(vals2, sc2, th2)
    assert df2["is_anomaly"].sum() == 0  # FSM never entered alert during stale_dropout!


def test_flatline_detection_respects_constant_channel_flag():
    v = np.sin(np.arange(300) / 10.0)
    v[100:250] = v[99]
    _, flags_dyn, _ = sanitize_telemetry_series(v, flatline_limit=50, is_constant_channel=False)
    _, flags_const, _ = sanitize_telemetry_series(v, flatline_limit=50, is_constant_channel=True)
    assert any(f == "flatline_sensor" for f in flags_dyn[150:250])
    assert all(f != "flatline_sensor" for f in flags_const)


def test_fault_injectors_target_exact_intervals():
    arr = np.zeros((200, 3), dtype=np.float32)
    arr[:, 0] = 0.25
    d = inject_dropout(arr, 50, 10)
    assert np.isnan(d[50:60, 0]).all() and (d[:50, 0] == 0.25).all() and (d[60:, 0] == 0.25).all()
    nb = inject_noise_burst(arr, 50, 20, sigma=0.5, seed=0)
    assert np.std(nb[50:70, 0]) > 0.1 and np.allclose(nb[:50, 0], 0.25)
    sd = inject_step_drift(arr, 100, magnitude=0.8)
    assert np.allclose(sd[:100, 0], 0.25) and np.allclose(sd[100:, 0], 1.05)
    fl = inject_flatline(np.arange(200, dtype=np.float32)[:, None], 80, 30)
    assert np.allclose(fl[80:110, 0], 79.0)


def test_attribution_and_report_export():
    rng = np.random.default_rng(42)
    n = 600
    v = 0.3 * np.sin(np.arange(n) / 20.0) + 0.02 * rng.standard_normal(n)
    cmds = np.zeros((n, 2), dtype=np.int8)
    cmds[395, 0] = 1
    v[400:440] += 1.2
    raw = np.column_stack([v, cmds]).astype(np.float32)
    det = ARXRidgeDetector(lags=20, alpha=10.0, use_commands=True).fit(raw, 350)
    fc = det.predict(raw)
    sc = det.score(raw)
    df = pd.DataFrame({
        "timestep": np.arange(n),
        "value": v,
        "cmd_0": cmds[:, 0],
        "cmd_1": cmds[:, 1],
        "arx_ridge_forecast": fc,
        "arx_ridge_score": sc,
    })
    inc = {"incident_id": "P-1-INC-001", "chan_id": "P-1", "start": 400, "end": 440, "raised_at": 400,
           "duration": 41, "peak_score": float(np.nanmax(sc[400:441])), "peak_ratio": 4.2, "severity": "high",
           "data_quality_notes": []}
    rep = explain_incident(inc, df, method="arx_ridge", detector=det, raw_array=raw, spacecraft="SMAP")
    assert rep["disclaimer"] == DISCLAIMER
    assert rep["forecast_residual"] is not None
    assert len(rep["arx_contributors"]) > 0
    assert any(c["command"] == "cmd_0" for c in rep["command_changes"])

    md = render_incident_markdown(rep)
    assert "P-1-INC-001" in md and "not a verified physical root cause" in md and "ARX-Ridge" in md
    parsed = json.loads(render_incident_json(rep))
    assert parsed["incident"]["incident_id"] == "P-1-INC-001"


def test_frame_to_array_handle_missing_opt_in():
    df = pd.DataFrame({"value": [0.1, np.nan, 0.3, np.inf]})
    with pytest.raises(ValueError):
        frame_to_array(df, n_features=1, handle_missing=False)
    arr, warns = frame_to_array(df, n_features=1, handle_missing=True)
    assert np.isfinite(arr).all()
    assert arr[1, 0] == pytest.approx(0.1)
    assert arr[3, 0] == pytest.approx(0.3)
    assert any("forward-filled" in w for w in warns)
