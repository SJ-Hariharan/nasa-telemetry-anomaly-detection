"""Statistically grounded incident attribution and exportable reports (Markdown / JSON).

Every statement is backed strictly by measured telemetry, forecast residuals, linear feature
weights, or command-transition counts. Never claims verified physical root cause.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.streaming.engine import Incident

DISCLAIMER = (
    "Statistical evidence only — indicates how and when the telemetry departed from training "
    "behaviour, not a verified physical root cause."
)


def explain_incident(
    incident: Incident | dict,
    table: pd.DataFrame,
    *,
    method: str = "",
    detector=None,
    raw_array: np.ndarray | None = None,
    spacecraft: str = "",
    pre_window: int = 200,
    cmd_window: int = 50,
) -> dict:
    """Build a statistically grounded attribution report for one detected incident."""
    inc = incident.to_dict() if isinstance(incident, Incident) else dict(incident)
    n = len(table)
    s = max(0, int(inc["start"]))
    e = min(n - 1, int(inc["end"]))
    vals = table["value"].to_numpy(dtype=np.float64)

    pre_s = max(0, s - pre_window)
    pre_vals = vals[pre_s:s]
    pre_vals = pre_vals[np.isfinite(pre_vals)]
    inc_vals = vals[s : e + 1]
    inc_vals = inc_vals[np.isfinite(inc_vals)]

    if pre_vals.size >= 5:
        pre_med = float(np.median(pre_vals))
        pre_iqr = float(np.quantile(pre_vals, 0.75) - np.quantile(pre_vals, 0.25))
        pre_sigma = max(pre_iqr / 1.349, 1e-6)
    else:
        pre_med, pre_iqr, pre_sigma = float("nan"), float("nan"), float("nan")

    if inc_vals.size:
        inc_min = float(np.min(inc_vals))
        inc_max = float(np.max(inc_vals))
        inc_med = float(np.median(inc_vals))
        peak_dev = float(np.max(np.abs(inc_vals - pre_med))) if np.isfinite(pre_med) else float("nan")
        z_shift = float(peak_dev / pre_sigma) if (np.isfinite(peak_dev) and np.isfinite(pre_sigma)) else float("nan")
    else:
        inc_min = inc_max = inc_med = peak_dev = z_shift = float("nan")

    excursion = {
        "pre_window_samples": int(pre_vals.size),
        "pre_median": pre_med if np.isfinite(pre_med) else None,
        "pre_iqr": pre_iqr if np.isfinite(pre_iqr) else None,
        "incident_min": inc_min if np.isfinite(inc_min) else None,
        "incident_max": inc_max if np.isfinite(inc_max) else None,
        "incident_median": inc_med if np.isfinite(inc_med) else None,
        "peak_abs_shift": peak_dev if np.isfinite(peak_dev) else None,
        "peak_robust_z_shift": round(z_shift, 2) if np.isfinite(z_shift) else None,
    }

    # Forecast residual summary when a forecast column is available
    fc_col = f"{method}_forecast" if f"{method}_forecast" in table.columns else ("forecast" if "forecast" in table.columns else None)
    forecast_summary = None
    peak_idx = s
    score_col = f"{method}_score" if f"{method}_score" in table.columns else ("score" if "score" in table.columns else None)
    if score_col is not None:
        seg_scores = table[score_col].to_numpy(dtype=np.float64)[s : e + 1]
        if np.isfinite(seg_scores).any():
            peak_idx = s + int(np.nanargmax(seg_scores))

    if fc_col is not None:
        fc = table[fc_col].to_numpy(dtype=np.float64)[s : e + 1]
        resid = np.abs(vals[s : e + 1] - fc)
        resid_ok = resid[np.isfinite(resid)]
        if resid_ok.size:
            forecast_summary = {
                "forecast_column": fc_col,
                "mean_abs_residual": float(np.mean(resid_ok)),
                "peak_abs_residual": float(np.max(resid_ok)),
                "peak_timestep": peak_idx,
            }

    # Exact linear feature attributions when an ARX/AR-Ridge detector is supplied
    arx_contributors: list[dict] = []
    if detector is not None and hasattr(detector, "feature_contributions") and raw_array is not None:
        base_t = max(detector.warmup, s - 10) if peak_idx > s + 10 else max(detector.warmup, s - 50)
        if base_t < peak_idx < len(raw_array):
            arx_contributors = detector.feature_contributions(raw_array, peak_idx, baseline_t=base_t, top_k=5)

    # Concurrent command transitions within [s - cmd_window, s + 10]
    cmd_cols = [c for c in table.columns if c.startswith("cmd_")]
    command_changes: list[dict] = []
    if cmd_cols:
        cs = max(1, s - cmd_window)
        ce = min(n - 1, s + 10)
        cmd_mat = table[cmd_cols].to_numpy(dtype=np.int8)
        for j, cname in enumerate(cmd_cols):
            diffs = np.flatnonzero(np.diff(cmd_mat[cs - 1 : ce + 1, j]) != 0)
            if diffs.size:
                command_changes.append(
                    {
                        "command": cname,
                        "transitions": int(diffs.size),
                        "first_transition_at": int(cs + diffs[0]),
                        "offset_from_onset": int(cs + diffs[0] - s),
                    }
                )
        command_changes.sort(key=lambda x: abs(x["offset_from_onset"]))
        command_changes = command_changes[:8]

    return {
        "disclaimer": DISCLAIMER,
        "spacecraft": spacecraft,
        "method": method,
        "incident": inc,
        "peak_timestep": peak_idx,
        "excursion": excursion,
        "forecast_residual": forecast_summary,
        "arx_contributors": arx_contributors,
        "command_changes": command_changes,
        "data_quality_notes": inc.get("data_quality_notes", []),
    }


def render_incident_markdown(report: dict) -> str:
    """Render an ``explain_incident`` dict into a crisp Markdown investigation report."""
    inc = report["incident"]
    exc = report["excursion"]
    lines = [
        f"# Incident Report: {inc.get('incident_id', 'INC')}",
        "",
        f"> **Disclaimer:** {report.get('disclaimer', DISCLAIMER)}",
        "",
        "## Summary",
        "| Field | Value |",
        "|---|---|",
        f"| Channel | `{inc.get('chan_id', '')}` ({report.get('spacecraft') or 'n/a'}) |",
        f"| Detector | `{report.get('method', '')}` |",
        f"| Severity | **{str(inc.get('severity', '')).upper()}** |",
        f"| Window (samples) | `[{inc.get('start')}, {inc.get('end')}]` (duration {inc.get('duration')}) |",
        f"| Alert raised at | sample `{inc.get('raised_at')}` |",
        f"| Peak score | `{inc.get('peak_score', 0.0):.4g}` ({inc.get('peak_ratio', 0.0):.2f}x threshold) |",
        f"| Data quality notes | {', '.join(report.get('data_quality_notes') or ['none'])} |",
        "",
        "## Telemetry Excursion (Statistical)",
        f"- Pre-incident baseline (`{exc.get('pre_window_samples')}` samples): median `{exc.get('pre_median')}`, IQR `{exc.get('pre_iqr')}`",
        f"- Incident range: `[{exc.get('incident_min')}, {exc.get('incident_max')}]` (median `{exc.get('incident_median')}`)",
        f"- Peak absolute shift: `{exc.get('peak_abs_shift')}` (robust z-shift: `{exc.get('peak_robust_z_shift')}`)",
    ]
    fc = report.get("forecast_residual")
    if fc:
        lines += [
            "",
            "## Forecast Residual",
            f"- Mean |actual − forecast|: `{fc['mean_abs_residual']:.4g}`",
            f"- Peak |actual − forecast|: `{fc['peak_abs_residual']:.4g}` at sample `{fc['peak_timestep']}`",
        ]
    arx = report.get("arx_contributors") or []
    if arx:
        lines += [
            "",
            "## Top Linear Term Contributors (ARX-Ridge Exact Decomposition)",
            "| Feature | Weight | Δ Input | Contribution |",
            "|---|---|---|---|",
        ]
        for row in arx:
            lines.append(
                f"| `{row['feature']}` | `{row['weight']:.4f}` | `{row['delta_input']:.4f}` | `{row['contribution']:.4f}` |"
            )
    cmds = report.get("command_changes") or []
    if cmds:
        lines += [
            "",
            "## Concurrent Command Activity (near onset)",
            "| Command | Transitions | First at sample | Offset vs onset |",
            "|---|---|---|---|",
        ]
        for c in cmds:
            lines.append(
                f"| `{c['command']}` | {c['transitions']} | `{c['first_transition_at']}` | `{c['offset_from_onset']:+d}` |"
            )
    return "\n".join(lines) + "\n"


def render_incident_json(report: dict) -> str:
    """Render an ``explain_incident`` dict as formatted JSON."""
    return json.dumps(report, indent=2, default=str) + "\n"
