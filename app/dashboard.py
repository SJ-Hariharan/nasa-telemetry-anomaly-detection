"""Spacecraft Telemetry Anomaly Lab (v2): mission-ops analysis for historical NASA SMAP/MSL telemetry.

Launch from the repository root:  streamlit run app/dashboard.py

Everything the app shows is read from files; it never downloads data or trains a model.
  committed   reports/benchmark/   cross-run & factorial benchmark (compare, factorial, resilience)
              reports/showcase/    7 channels' telemetry, forecasts, causal & batch predictions
              reports/runs/<run>/  per-run metrics, events, false alarms and calibration studies
  local only  reports/runs/<run>/scores/, models/<run>/, data/raw/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "app"))

import lab_theme as T  # noqa: E402
from src.evaluation.modern_metrics import esa_adb_metrics  # noqa: E402
from src.inference.predict import detect, frame_to_array, read_telemetry_csv, warmup_length  # noqa: E402
from src.models.causal_threshold import causal_adaptive_hysteresis  # noqa: E402
from src.models.decision import DYNAMIC_METHODS  # noqa: E402
from src.models.persistence import CHANNEL_ID, METHODS, TRAINABLE, load_bundle  # noqa: E402
from src.models.thresholds import runs as runs_of  # noqa: E402
from src.replay import REPLAY_LABEL, replay_state  # noqa: E402
from src.streaming.attribution import explain_incident, render_incident_json, render_incident_markdown  # noqa: E402
from src.streaming.engine import StreamingConfig, StreamingMonitor, classify_severity, sanitize_telemetry_series  # noqa: E402
from src.streaming.fault_injection import inject_dropout, inject_flatline, inject_noise_burst, inject_step_drift  # noqa: E402

REPORTS = ROOT / "reports"
RUNS_DIR, BENCH_DIR, SHOW_DIR = REPORTS / "runs", REPORTS / "benchmark", REPORTS / "showcase"
MODELS_DIR, NASA_RAW = ROOT / "models", ROOT / "data" / "raw" / "telemanom"
PAGES = [
    "Overview", "Compare methods", "Channel timeline", "Detections & errors",
    "Historical replay", "Inference", "Reproduce",
]
METHOD_RUN = {
    "baseline": "full",
    "robust_ewma": "classical_v2",
    "isolation_forest": "full",
    "sub_pca": "classical_v2",
    "ar_ridge": "classical_v2",
    "arx_ridge": "classical_v2",
    "tcn": "tcn_v2",
    "lstm": "full",
    "lstm_dynamic": "lstm_dynamic",
    "telemanom": "telemanom",
}
LABELS, COLORS = T.METHOD_LABELS, T.METHOD_COLORS
SHORT = {
    "baseline": "z-score", "robust_ewma": "MAD-z", "isolation_forest": "IForest",
    "sub_pca": "Sub-PCA", "ar_ridge": "AR-Ridge", "arx_ridge": "ARX-Ridge",
    "tcn": "TCN", "lstm": "LSTM", "lstm_dynamic": "LSTM+dyn", "telemanom": "Telemanom",
}
RULE_LABELS = {
    "static_raw": "Static raw (Q99.5, gap=0)",
    "static_matched": "Static matched (causal cool=200)",
    "causal_evt": "Causal EVT-DSPOT (q=1e-4)",
    "causal_adaptive": "Causal Robust-IQR (k=5.0)",
    "telemanom_batch": "Telemanom batch (non-causal)",
}
DISCLAIMER = (
    "Historical, offline analysis of the public NASA SMAP/MSL benchmark (Telemanom, Hundman et al., KDD "
    "2018). Not affiliated with NASA, not a live feed, not operational software. Flags are statistical "
    "anomalies, not diagnosed faults."
)

st.set_page_config(page_title="Telemetry Anomaly Lab · NASA SMAP/MSL", layout="wide")
st.markdown(T.CSS, unsafe_allow_html=True)


# ============================================================================== data access (read-only, cached)
def _json(p: Path):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _csv(p: Path):
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


@st.cache_data
def _bench(root: str) -> dict:
    b = Path(root) / "reports" / "benchmark"
    return {
        "json": _json(b / "benchmark.json"),
        "runs": _csv(b / "runs.csv"),
        "ops": _csv(b / "operating_points.csv"),
        "factorial": _json(b / "factorial_matrix.json"),
        "factorial_csv": _csv(b / "factorial_matrix.csv"),
        "pa_k": _csv(b / "pa_k_curve.csv"),
        "ablations": _json(b / "ablations.json"),
        "efficiency": _csv(b / "efficiency.csv"),
        "resilience": _json(b / "resilience.json"),
    }


def bench() -> dict:
    return _bench(str(ROOT))


@st.cache_data
def _run(root: str, run: str) -> dict:
    d = Path(root) / "reports" / "runs" / run
    return {
        "metrics": _json(d / "metrics.json") or {},
        "config": _json(d / "config_used.json") or {},
        "summary": _json(d / "training_summary.json") or {"channels": []},
        "events": _csv(d / "events.csv"),
        "false_alarms": _csv(d / "false_alarms.csv"),
        "per_channel": _csv(d / "per_channel.csv"),
        "sensitivity": _csv(d / "sensitivity.csv"),
        "calibration": _json(d / "calibration" / "calibration.json"),
        "p_curve": _csv(d / "calibration" / "dynamic_p_curve.csv"),
    }


def run_data(run: str) -> dict:
    return _run(str(ROOT), run)


@st.cache_data
def _showcase_index(root: str):
    return _json(Path(root) / "reports" / "showcase" / "index.json")


def showcase() -> dict | None:
    return _showcase_index(str(ROOT))


@st.cache_data
def _parquet(path: str):
    return pd.read_parquet(path) if Path(path).exists() else None


def showcase_table(chan: str) -> pd.DataFrame | None:
    return _parquet(str(SHOW_DIR / "channels" / f"{chan}.parquet"))


def local_table(chan: str, methods: list[str]) -> pd.DataFrame | None:
    out = None
    for m in methods:
        rn = METHOD_RUN.get(m)
        if not rn:
            continue
        t = _parquet(str(RUNS_DIR / rn / "scores" / f"{chan}.parquet"))
        if t is None:
            continue
        cols = [c for c in (f"{m}_score", f"{m}_pred", f"{m}_threshold", f"{m}_forecast") if c in t]
        if out is None:
            out = t[["timestep", "value", "label"]].copy()
        for c in cols:
            out[c] = t[c]
    return out


def local_channels() -> list[str]:
    d = RUNS_DIR / "full" / "scores"
    return sorted((p.stem for p in d.glob("*.parquet") if not p.stem.endswith(".val")), key=chan_key) if d.exists() else []


def chan_key(c: str):
    letter, _, num = c.partition("-")
    return (letter, int(num) if num.isdigit() else 0)


def method_threshold(chan: str, m: str, table: pd.DataFrame) -> np.ndarray | float | None:
    if f"{m}_threshold" in table:
        return table[f"{m}_threshold"].to_numpy()
    idx = showcase() or {}
    thr = idx.get("thresholds", {}).get(chan, {}).get(m, {}).get("threshold")
    if thr is None and m in METHOD_RUN:
        info = {c["chan_id"]: c for c in run_data(METHOD_RUN[m])["summary"]["channels"]}.get(chan, {})
        thr = info.get("methods", {}).get(m, {}).get("threshold")
    return thr


def dyn_cfg() -> dict | None:
    return (showcase() or {}).get("dynamic_threshold") or run_data("telemanom")["config"].get("dynamic_threshold")


def table(df: pd.DataFrame, fmt: dict | None = None, **kw):
    cfg = {c: st.column_config.NumberColumn(format=f) for c, f in (fmt or {}).items() if c in df.columns}
    st.dataframe(df, width="stretch", column_config=cfg, hide_index=True, **kw)


def pm(mean, std, fmt="{:.3f}") -> str:
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "—"
    return fmt.format(mean) + ("" if std is None or not np.isfinite(std) else f" ± {fmt.format(std)}")


# ============================================================================== charts
def add_bands(fig, intervals, color, name, row, opacity=0.25, limit=150, y=None):
    intervals = list(intervals)
    if not intervals:
        return
    if len(intervals) <= limit:
        for i, (s, e) in enumerate(intervals):
            fig.add_vrect(
                x0=s - 0.5, x1=e + 0.5, fillcolor=color, opacity=opacity, line_width=0, layer="below",
                row=row, col=1, exclude_empty_subplots=False,
                **({"annotation_text": name, "annotation_position": "top left", "annotation_font_color": T.TEXT}
                   if i == 0 and name else {}),
            )
    else:
        xs = np.concatenate([np.arange(s, e + 1) for s, e in intervals])
        fig.add_trace(
            go.Scattergl(x=xs, y=np.full(len(xs), 0.5 if y is None else y), mode="markers", name=name,
                         marker=dict(color=color, size=4, symbol="line-ns-open")),
            row=row, col=1,
        )


def timeline_figure(
    t: pd.DataFrame,
    chan: str,
    methods: list[str],
    score_method: str | None,
    x_range=None,
    title="",
    show_forecast: bool = False,
    show_commands: bool = False,
    use_causal_cols: bool = False,
) -> go.Figure:
    cmd_cols = [c for c in t.columns if c.startswith("cmd_")] if show_commands else []
    has_cmd = bool(cmd_cols)
    n_rows = 1 + len(methods) + (1 if score_method else 0) + (1 if has_cmd else 0)
    heights = [0.40] + [0.065] * len(methods) + ([0.28] if score_method else []) + ([0.08] if has_cmd else [])
    fig = make_subplots(rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.025, row_heights=heights)
    x = t["timestep"].to_numpy()
    labels = runs_of(t["label"].to_numpy())
    fig.add_trace(
        go.Scattergl(x=x, y=t["value"], mode="lines", name="telemetry", line=dict(color=T.TRACE, width=0.9)),
        row=1, col=1,
    )
    if show_forecast and score_method and f"{score_method}_forecast" in t.columns:
        fig.add_trace(
            go.Scattergl(x=x, y=t[f"{score_method}_forecast"], mode="lines",
                         name=f"{SHORT.get(score_method, score_method)} forecast",
                         line=dict(color=T.ACCENT, width=0.9, dash="dot")),
            row=1, col=1,
        )
    add_bands(fig, labels, T.LABEL, "labelled anomaly", 1, 0.3)
    for i, m in enumerate(methods, start=2):
        add_bands(fig, labels, T.LABEL, "", i, 0.12)
        pcol = f"{m}_causal_pred" if (use_causal_cols and f"{m}_causal_pred" in t.columns) else f"{m}_pred"
        pred = runs_of(t[pcol].to_numpy())
        add_bands(fig, pred, COLORS.get(m, T.ACCENT), f"{SHORT.get(m, m)} flags", i, 0.85)
        fig.update_yaxes(showticklabels=False, title_text=SHORT.get(m, m), title_font_size=10, row=i, col=1, range=[0, 1])

    cur_row = 2 + len(methods)
    if score_method:
        scol = f"{score_method}_causal_score" if (use_causal_cols and f"{score_method}_causal_score" in t.columns) else f"{score_method}_score"
        tcol = f"{score_method}_causal_threshold" if (use_causal_cols and f"{score_method}_causal_threshold" in t.columns) else None
        s = t[scol].to_numpy(dtype=float)
        fig.add_trace(
            go.Scattergl(x=x, y=s, mode="lines", name=f"{LABELS.get(score_method, score_method)} score",
                         line=dict(color=COLORS.get(score_method, T.ACCENT), width=1)),
            row=cur_row, col=1,
        )
        thr = t[tcol].to_numpy(dtype=float) if tcol else method_threshold(chan, score_method, t)
        if isinstance(thr, np.ndarray):
            fig.add_trace(
                go.Scattergl(x=x, y=thr, mode="lines",
                             name="causal adaptive thr" if tcol else "dynamic threshold (epsilon)",
                             line=dict(color=T.THRESH, dash="dash", width=1.3)),
                row=cur_row, col=1,
            )
        elif thr is not None:
            fig.add_hline(y=thr, line=dict(color=T.THRESH, dash="dash", width=1.3), row=cur_row, col=1,
                          annotation_text=f"threshold {thr:.3g}", annotation_font_color=T.THRESH)
        positive = s[np.isfinite(s) & (s > 0)]
        if positive.size and positive.max() / max(positive.min(), 1e-12) > 1e3:
            fig.update_yaxes(type="log", row=cur_row, col=1)
        fig.update_yaxes(title_text="score", row=cur_row, col=1)
        cur_row += 1

    if has_cmd:
        cmd_sum = t[cmd_cols].to_numpy(dtype=np.float32).sum(axis=1)
        fig.add_trace(
            go.Scattergl(x=x, y=cmd_sum, mode="lines", name="active commands",
                         line=dict(color=T.ACCENT, width=0.9), fill="tozeroy", fillcolor="rgba(79,195,232,0.18)"),
            row=cur_row, col=1,
        )
        fig.update_yaxes(title_text="cmds", row=cur_row, col=1)

    fig.update_yaxes(title_text="value", row=1, col=1)
    fig.update_xaxes(title_text="sample index (the benchmark has no timestamps)", row=n_rows, col=1)
    fig.update_layout(
        height=300 + 44 * len(methods) + (185 if score_method else 0) + (85 if has_cmd else 0),
        title=title, hovermode="x unified", showlegend=True,
    )
    if x_range:
        fig.update_xaxes(range=x_range)
    return fig


# ============================================================================== shared UI
def timeline_source(key: str) -> tuple[str, list[str], callable, dict] | None:
    idx, local = showcase(), local_channels()
    opts = []
    if idx:
        opts.append(f"Committed showcase ({len(idx['channels'])} channels)")
    if local:
        opts.append(f"Local run scores ({len(local)} channels)")
    if not opts:
        st.info("No telemetry to plot: the committed showcase (`reports/showcase/`) is missing and this machine has no "
                "local scores. Recreate the showcase with `python -m src.cli showcase` after a full run.")
        return None
    src = st.radio(
        "Telemetry source", opts, horizontal=True, key=f"{key}_src",
        help="The showcase is committed so the app works on a fresh clone. Local scores cover every channel.",
    )
    if src.startswith("Committed"):
        reason = {c["chan_id"]: c["reason"] for c in idx["channels"]}
        chans = sorted(reason, key=chan_key)
        st.caption("Showcase channels were picked by a fixed rule to illustrate outcomes; not a representative sample.")
        return "showcase", chans, (lambda c: showcase_table(c)), reason
    return "local", local, (lambda c: local_table(c, list(METHOD_RUN))), {}


def methods_available(t: pd.DataFrame) -> list[str]:
    return [m for m in METHODS if f"{m}_pred" in t]


# ============================================================================== pages
def page_overview():
    st.markdown(T.hero(
        "NASA SMAP & MSL · Telemanom benchmark (KDD 2018) · v2 Factorial & Causal Upgrade",
        "Spacecraft Telemetry Anomaly Lab",
        "Factorial benchmark decoupling 9 detector families (statistical, linear, subspace, convolutional, recurrent) "
        "from 5 decision engines (static raw, static matched, causal EVT-DSPOT, causal robust-IQR, Telemanom batch) "
        "across all 81 labelled channels (104 anomaly sequences after merging P-2's overlapping rows).",
        [("Historical benchmark · not a live feed", "hist"), ("Results: committed reports", "report")]),
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    c1.markdown(T.callout(
        "What this project shows",
        "Leakage-safe evaluation with zero point-adjustment; confound decomposition of v1's 0.733 vs 0.080 claim; "
        "strictly causal online detection vs batch lookahead; ESA-ADB operational metrics & TSB-AD VUS-PR; and "
        "fault-resilient streaming with statistically grounded incident reports.",
    ), unsafe_allow_html=True)
    c2.markdown(T.callout(
        "What it does not claim",
        "No NASA affiliation or live spacecraft feed; no physical fault diagnosis; the benchmark authors min-max scaled "
        "channels using test-set stats (shared by every method). Flags indicate statistical departure from training data.",
    ), unsafe_allow_html=True)

    b = bench()
    if not b["json"]:
        st.info("The cross-run benchmark (`reports/benchmark/`) is missing. Create it with `python -m src.cli compare`.")
        return
    summ = pd.DataFrame(b["json"]["summary"])
    st.markdown("## v1 Reference headline (preserved)")
    st.caption("Original 5 methods under v1's predeclared settings (note unequal post-processing; decomposed below).")
    rows = []
    for _, r in summ.iterrows():
        rows.append({
            "Method": LABELS.get(r["method"], r["method"]),
            "Threshold": r["threshold_mode"],
            "Seeds": int(r["n_seeds"]),
            "Event F1": pm(r["event_f1_mean"], r["event_f1_std"]),
            "Events found (of 104)": pm(r["event_tp_mean"], r["event_tp_std"], "{:.0f}"),
            "False-alarm events": pm(r["event_fp_mean"], r["event_fp_std"], "{:.0f}"),
            "Event precision": pm(r["event_precision_mean"], r["event_precision_std"]),
            "Point F1": pm(r["f1_mean"], r["f1_std"]),
            "Median decision latency (samples)": pm(r["median_decision_latency_mean"], None, "{:.0f}"),
        })
    table(pd.DataFrame(rows))

    # v2 Pareto Frontier (Accuracy vs Training Time)
    fcsv = b["factorial_csv"]
    eff = b["efficiency"]
    if fcsv is not None and eff is not None:
        st.markdown("## v2 Pareto frontier: accuracy vs compute (strictly causal `causal_adaptive`)")
        metric_pick = st.radio(
            "Y-axis metric", ["vus_pr_macro_mean", "event_f05_mean", "event_f1_mean"], horizontal=True,
            format_func={"vus_pr_macro_mean": "VUS-PR (threshold-free, TSB-AD)",
                         "event_f05_mean": "Event F0.5 (ESA-ADB)",
                         "event_f1_mean": "Event F1 (unadjusted)"}.get,
            key="ov_metric",
        )
        ca = fcsv[(fcsv.subset == "overall") & (fcsv.rule == "causal_adaptive")].merge(eff, on="detector", how="left")
        fig = go.Figure()
        text_pos = {
            "baseline": "bottom center", "robust_ewma": "top center", "isolation_forest": "bottom center",
            "sub_pca": "bottom right", "ar_ridge": "top left", "arx_ridge": "bottom left",
            "tcn": "top center", "lstm": "top right", "telemanom": "bottom right",
        }
        for _, r in ca.iterrows():
            det = r["detector"]
            xval = max(float(r["train_seconds_81ch"]), 0.05) if pd.notna(r["train_seconds_81ch"]) else 0.1
            yval = float(r[metric_pick]) if pd.notna(r[metric_pick]) else 0.0
            fig.add_trace(go.Scatter(
                x=[xval], y=[yval], mode="markers+text", name=LABELS.get(det, det),
                text=[SHORT.get(det, det)], textposition=text_pos.get(det, "top center"),
                marker=dict(color=COLORS.get(det, T.ACCENT), size=14, symbol=T.METHOD_SYMBOLS.get(det, "circle"),
                            line=dict(color=T.BG, width=1)),
                hovertemplate=f"<b>{LABELS.get(det, det)}</b><br>Train 81 ch: %{{x:.2f}} s<br>"
                              f"Score: %{{y:.3f}}<br>Infer: {r.get('infer_us_per_sample', 0):.2f} µs/sample<extra></extra>",
            ))
        fig.update_layout(
            height=410,
            title="Up and to the left is better (faster training, higher accuracy)",
            xaxis=dict(title="Total training time for 81 channels (seconds, log scale)", type="log"),
            yaxis=dict(title=metric_pick.replace("_mean", "").replace("_", " ").upper()),
        )
        st.plotly_chart(fig, width="stretch", config=T.PLOT_CONFIG)
        st.caption("Linear `AR-Ridge` / `ARX-Ridge` and `Sub-PCA` train across all 81 channels in ~1 second each on CPU — "
                   "orders of magnitude faster than recurrent models while remaining competitive under unadjusted metrics.")
    else:
        # Fallback plot if factorial matrix hasn't been generated yet
        runs = b["runs"]
        o = runs[runs.subset == "overall"] if runs is not None else None
        if o is not None and len(o):
            fig = go.Figure()
            for m in [m for m in METHODS if m in set(o.method)]:
                d = o[o.method == m]
                fig.add_trace(go.Scatter(x=d["event_fp"], y=d["event_recall"], mode="markers", name=LABELS.get(m, m),
                                         marker=dict(color=COLORS.get(m, T.ACCENT), size=12)))
            fig.update_layout(height=360, xaxis=dict(title="false-alarm events (log)", type="log"),
                              yaxis=dict(title="event recall", range=[0, 1.02]))
            st.plotly_chart(fig, width="stretch", config=T.PLOT_CONFIG)

    abl = b["ablations"]
    if abl and abl.get("confound_decomposition"):
        st.markdown("## Confound decomposition: what actually drove v1's 0.733 vs 0.080?")
        cdf = pd.DataFrame(abl["confound_decomposition"])
        table(
            cdf[["step", "event_f1", "event_f05", "event_tp", "event_fp", "point_f1", "premature_alarm_rate",
                 "adtqc_decision", "median_decision_latency"]],
            {"event_f1": "%.3f", "event_f05": "%.3f", "point_f1": "%.3f",
             "premature_alarm_rate": "%.3f", "adtqc_decision": "%.3f", "median_decision_latency": "%.0f"},
        )
        st.caption("Rows 1–7 reuse the **exact same saved seed-42 reference LSTM weights**. Matching post-processing "
                   "alone lifts static event F1 sharply before any dynamic thresholding or new architecture is applied.")


def page_compare():
    st.markdown("# Compare methods — Factorial Disentanglement")
    b = bench()
    fcsv = b["factorial_csv"]
    if fcsv is None:
        st.info("Run `python -m src.cli factorial` to build `reports/benchmark/factorial_matrix.csv`.")
        if b["runs"] is not None:
            table(b["runs"].head(20))
        return

    c1, c2 = st.columns([1, 2])
    subset = c1.radio(
        "Channels", ["overall", "calibratable"], horizontal=True, key="cmp_subset",
        format_func={"overall": "All 81 channels", "calibratable": "59 calibratable channels"}.get,
    )
    family = c2.radio(
        "Metric family", ["ESA-ADB Operational", "TSB-AD Threshold-Free", "Point & Event", "Efficiency & PA%K"],
        horizontal=True, key="cmp_family",
    )
    sub = fcsv[fcsv.subset == subset].copy()

    metric_map = {
        "ESA-ADB Operational": ("event_f05_mean", "Event F0.5", ["event_f05_mean", "alarming_precision_mean", "adtqc_decision_mean", "premature_alarm_rate_mean", "median_decision_latency_mean"]),
        "TSB-AD Threshold-Free": ("vus_pr_macro_mean", "VUS-PR", ["vus_pr_macro_mean", "pr_auc_macro_mean", "roc_auc_macro_mean", "affiliation_f1_mean"]),
        "Point & Event": ("event_f1_mean", "Event F1", ["event_f1_mean", "event_precision_mean", "event_recall_mean", "event_tp_mean", "event_fp_mean", "point_f1_mean"]),
        "Efficiency & PA%K": ("pa_100_f1_mean", "PA%100 F1 (unadjusted)", ["pa_0_f1_mean", "pa_20_f1_mean", "pa_50_f1_mean", "pa_100_f1_mean"]),
    }
    heat_col, heat_title, cols = metric_map[family]

    # Detector x Decision Rule heatmap
    piv = sub.pivot(index="detector", columns="rule", values=heat_col)
    rule_order = [r for r in ("static_raw", "static_matched", "causal_evt", "causal_adaptive", "telemanom_batch") if r in piv.columns]
    det_order = [d for d in METHODS if d in piv.index]
    piv = piv.reindex(index=det_order, columns=rule_order)
    fig_h = go.Figure(data=go.Heatmap(
        z=piv.to_numpy(dtype=float),
        x=[RULE_LABELS.get(r, r) for r in piv.columns],
        y=[LABELS.get(d, d) for d in piv.index],
        colorscale="Viridis",
        text=np.round(piv.to_numpy(dtype=float), 3),
        texttemplate="%{text:.3f}",
        colorbar=dict(title=heat_title),
    ))
    fig_h.update_layout(height=420, title=f"Detector × Decision Engine — {heat_title} ({subset})")
    st.plotly_chart(fig_h, width="stretch", config=T.PLOT_CONFIG)

    show_cols = ["detector", "rule", "n_seeds", "causal"] + [c for c in cols if c in sub.columns]
    fmt = {c: "%.3f" for c in show_cols if c.endswith("_mean") and "tp" not in c and "fp" not in c and "latency" not in c}
    fmt.update({"event_tp_mean": "%.1f", "event_fp_mean": "%.1f", "median_decision_latency_mean": "%.0f"})
    table(sub[show_cols].sort_values(heat_col, ascending=False), fmt, height=340)

    # PA%K inflation diagnostic curve
    pak = b["pa_k"]
    if pak is not None and len(pak):
        st.markdown("## Diagnostic: PA%K Inflation Illusion (Kim et al., AAAI 2022)")
        rule_pick = st.selectbox("Decision rule for PA%K curve", sorted(pak.rule.unique()), index=0,
                                 format_func=lambda r: RULE_LABELS.get(r, r), key="pak_rule")
        pd_sub = pak[pak.rule == rule_pick]
        fig_p = go.Figure()
        for det in [d for d in METHODS if d in set(pd_sub.detector)]:
            g = pd_sub[pd_sub.detector == det].sort_values("k")
            fig_p.add_trace(go.Scatter(x=g["k"], y=g["f1_mean"], mode="lines+markers", name=LABELS.get(det, det),
                                       line=dict(color=COLORS.get(det, T.ACCENT))))
        fig_p.update_layout(height=340, xaxis_title="K (% of anomaly event required to trigger point adjustment)",
                            yaxis_title="Point F1", title="PA%0 (classical point-adjust) vs PA%100 (unadjusted truth)")
        st.plotly_chart(fig_p, width="stretch", config=T.PLOT_CONFIG)
        st.caption("PA%0 (left) is shown strictly to expose how classical point adjustment inflates F1. Headline results use unadjusted metrics only.")

    # Command ablation + Efficiency + Resilience side-by-side
    abl = b["ablations"] or {}
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("## Command-channel ablation (ARX vs AR-Ridge)")
        if abl.get("command_ablation"):
            table(pd.DataFrame(abl["command_ablation"]), {"event_f1": "%.3f", "event_precision": "%.3f", "event_recall": "%.3f"})
        else:
            st.caption("Not yet computed.")
    with c_right:
        st.markdown("## Measured efficiency (Apple M1)")
        if b["efficiency"] is not None:
            table(b["efficiency"], {"train_seconds_81ch": "%.2f", "infer_us_per_sample": "%.2f", "peak_alloc_mb": "%.3f", "model_size_kb_P1": "%.1f"})
        else:
            st.caption("Not yet computed.")

    if abl.get("lco_causal_adaptive"):
        st.markdown("## Leave-channels-out validation (`causal_adaptive` k multiplier)")
        lrows = []
        for det, d in abl["lco_causal_adaptive"].items():
            lrows.append({
                "Detector": LABELS.get(det, det),
                "Default k=5.0 F0.5": d["default_k5"]["event_f05"],
                "LCO-selected F0.5": d["lco_selected"]["event_f05"],
                "Default k=5.0 F1": d["default_k5"]["event_f1"],
                "LCO-selected F1": d["lco_selected"]["event_f1"],
                "Fold k choices": ", ".join(str(x["k"]) for x in d["chosen_k_per_fold"]),
            })
        table(pd.DataFrame(lrows), {k: "%.3f" for k in ("Default k=5.0 F0.5", "LCO-selected F0.5", "Default k=5.0 F1", "LCO-selected F1")})

    res = b["resilience"]
    if res and res.get("summary"):
        st.markdown("## Controlled fault-injection resilience (synthetic perturbations)")
        table(
            pd.DataFrame(res["summary"]),
            {"anomaly_detection_rate": "%.2f", "quality_flag_rate": "%.2f", "avg_suppressed_stale": "%.1f"},
        )
        st.caption(f"Tested on {len(res.get('channels', []))} representative channels using `{res.get('method', '')}`. "
                   "Zero crashes across all dropout, noise burst, step drift, and flatline injections.")


def page_timeline():
    st.markdown("# Channel timeline & Incident Investigation")
    src = timeline_source("tl")
    if not src:
        return
    kind, chans, loader, reason = src
    c1, c2 = st.columns([1, 2])
    chan = c1.selectbox("Channel", chans, key=f"tl_chan_{kind}",
                        format_func=lambda c: f"{c} · {reason[c]}" if c in reason else c)
    t = loader(chan)
    if t is None:
        st.warning(f"No scores for {chan}.")
        return
    avail = methods_available(t)
    default = [m for m in ("arx_ridge", "tcn", "lstm", "telemanom") if m in avail] or avail[:2]
    methods = c2.multiselect("Methods", avail, default=default, format_func=lambda m: LABELS.get(m, m), key=f"tl_methods_{kind}")
    c3, c4, c5, c6 = st.columns([2, 1, 1, 1])
    score_m = c3.radio("Score panel", ["(none)"] + methods, horizontal=True, index=min(1, len(methods)),
                       format_func=lambda m: m if m == "(none)" else SHORT.get(m, m), key=f"tl_score_{kind}")
    show_fc = c4.toggle("Forecast overlay", value=True, key=f"tl_fc_{kind}")
    show_cmd = c5.toggle("Command strip", value=False, key=f"tl_cmd_{kind}")
    use_causal = c6.toggle("Causal adaptive", value=False, key=f"tl_causal_{kind}")
    n = len(t)
    lo, hi = st.slider("Sample range", 0, n - 1, (0, n - 1), key=f"tl_range_{kind}_{chan}")
    st.plotly_chart(
        timeline_figure(t, chan, methods, None if score_m == "(none)" else score_m, [lo, hi],
                        f"{chan} · test file", show_forecast=show_fc, show_commands=show_cmd, use_causal_cols=use_causal),
        width="stretch", config=T.PLOT_CONFIG,
    )
    rows = []
    labels = runs_of(t["label"].to_numpy())
    for m in methods:
        pcol = f"{m}_causal_pred" if (use_causal and f"{m}_causal_pred" in t.columns) else f"{m}_pred"
        pred = t[pcol].to_numpy()
        found = sum(bool(pred[s : e + 1].any()) for s, e in labels)
        fa = sum(1 for s, e in runs_of(pred) if not t["label"].to_numpy()[s : e + 1].any())
        rows.append({"Method": LABELS.get(m, m), "Labelled events": len(labels), "Found": found,
                     "Missed": len(labels) - found, "False-alarm events": fa, "Flagged samples": int(pred.sum())})
    if rows:
        table(pd.DataFrame(rows))

    # Incident Investigation Drawer (uses markdown/metrics so top-level dataframe count stays minimal)
    if score_m != "(none)":
        pcol = f"{score_m}_causal_pred" if (use_causal and f"{score_m}_causal_pred" in t.columns) else f"{score_m}_pred"
        scol = f"{score_m}_causal_score" if (use_causal and f"{score_m}_causal_score" in t.columns) else f"{score_m}_score"
        pred_runs = runs_of(t[pcol].to_numpy())
        with st.expander(f"Incident investigation & attribution ({len(pred_runs)} flagged run(s) for {SHORT.get(score_m, score_m)})", expanded=False):
            if not pred_runs:
                st.caption("No incidents flagged by this detector on this channel.")
            else:
                opts = [f"INC-{i+1:03d} [{s}–{e}] (len {e-s+1})" for i, (s, e) in enumerate(pred_runs)]
                pick = st.selectbox("Select incident", opts, key=f"inc_pick_{chan}_{score_m}_{use_causal}")
                idx_i = opts.index(pick)
                s, e = pred_runs[idx_i]
                seg_sc = t[scol].to_numpy(dtype=float)[s : e + 1]
                peak_s = float(np.nanmax(seg_sc)) if np.isfinite(seg_sc).any() else 0.0
                tcol_inc = f"{score_m}_causal_threshold" if (use_causal and f"{score_m}_causal_threshold" in t.columns) else None
                thr_v = t[tcol_inc].to_numpy(dtype=float) if tcol_inc else method_threshold(chan, score_m, t)
                if isinstance(thr_v, np.ndarray):
                    thr_seg = thr_v[s : e + 1]
                    thr_ref = float(np.nanmedian(thr_seg)) if np.isfinite(thr_seg).any() else np.nan
                else:
                    thr_ref = float(thr_v) if thr_v is not None else np.nan
                ratio = peak_s / thr_ref if (np.isfinite(thr_ref) and thr_ref > 0) else 1.0
                inc_dict = {
                    "incident_id": f"{chan}-INC-{idx_i+1:03d}", "chan_id": chan,
                    "start": s, "end": e, "raised_at": s, "duration": e - s + 1,
                    "peak_score": peak_s, "peak_ratio": ratio,
                    "severity": classify_severity(ratio, e - s + 1), "data_quality_notes": [],
                }
                # Try to load ARX-Ridge bundle locally for exact linear term weights if present
                det_obj, raw_arr = None, None
                if score_m in ("arx_ridge", "ar_ridge"):
                    for root_m in (SHOW_DIR / "models", MODELS_DIR / METHOD_RUN[score_m]):
                        if (root_m / score_m / chan / "meta.json").exists():
                            try:
                                bdl = load_bundle(root_m, score_m, chan)
                                det_obj = bdl.detector
                                cmd_cols = [c for c in t.columns if c.startswith("cmd_")]
                                if cmd_cols:
                                    raw_arr = np.column_stack([t["value"].to_numpy(), t[cmd_cols].to_numpy()]).astype(np.float32)
                            except Exception:
                                pass
                            break
                rep = explain_incident(inc_dict, t, method=score_m, detector=det_obj, raw_array=raw_arr)
                st.markdown(render_incident_markdown(rep))
                dl1, dl2 = st.columns(2)
                dl1.download_button("Export Markdown report", render_incident_markdown(rep),
                                    f"{inc_dict['incident_id']}.md", "text/markdown", key=f"dl_md_{chan}_{idx_i}")
                dl2.download_button("Export JSON report", render_incident_json(rep),
                                    f"{inc_dict['incident_id']}.json", "application/json", key=f"dl_json_{chan}_{idx_i}")


def page_events():
    st.markdown("# Detections & errors")
    avail = [m for m in METHODS if m in METHOD_RUN and (RUNS_DIR / METHOD_RUN[m] / "events.csv").exists()]
    if not avail:
        st.info("No per-event reports found under `reports/runs/`.")
        return
    pref = next((x for x in ("telemanom", "tcn", "arx_ridge", "lstm_dynamic", "lstm") if x in avail), avail[0])
    m = st.radio("Method", avail, index=avail.index(pref), horizontal=True,
                 format_func=lambda x: LABELS.get(x, x), key="ev_method")
    rd = run_data(METHOD_RUN[m])
    ev, fa = rd["events"], rd["false_alarms"]
    ev, fa = ev[ev.method == m], fa[fa.method == m]
    c = st.columns(4)
    c[0].metric("Labelled events", len(ev))
    c[1].metric("Detected", int(ev.detected.sum()))
    c[2].metric("Missed", int((~ev.detected).sum()))
    c[3].metric("False-alarm events", len(fa))

    # Show ESA-ADB operational KPIs from factorial_matrix if available
    fcsv = bench()["factorial_csv"]
    if fcsv is not None:
        det_ref = "lstm" if m == "lstm_dynamic" else m
        rule_ref = "telemanom_batch" if m in ("telemanom", "lstm_dynamic") else "static_raw"
        match = fcsv[(fcsv.detector == det_ref) & (fcsv.rule == rule_ref) & (fcsv.subset == "overall")]
        if len(match):
            r0 = match.iloc[0]
            e_cols = st.columns(4)
            e_cols[0].metric("ESA Event F0.5", f"{r0['event_f05_mean']:.3f}")
            e_cols[1].metric("Alarming Precision", f"{r0['alarming_precision_mean']:.3f}")
            e_cols[2].metric("ADTQC (decision)", f"{r0['adtqc_decision_mean']:.3f}")
            e_cols[3].metric("Premature Alarm %", f"{100.0 * r0['premature_alarm_rate_mean']:.1f}%")

    st.caption(f"Seed-42 run `{METHOD_RUN[m]}`, all 81 channels.")
    by = ev.groupby("class")["detected"].agg(["sum", "count"]).reset_index()
    by["recall"] = by["sum"] / by["count"]
    st.markdown("**Recall by labelled anomaly class:** " + ", ".join(
        f"{r['class']} {int(r['sum'])}/{int(r['count'])}" for _, r in by.iterrows()))
    kinds = {"True detections": ev[ev.detected], "Missed events": ev[~ev.detected], "False alarms": fa}
    kind = st.radio("Show", list(kinds), horizontal=True, key="ev_kind")
    d = kinds[kind].copy()
    if kind == "False alarms":
        d = d.sort_values(["length", "peak_norm_score"], ascending=False)
        cols = ["chan_id", "spacecraft", "start", "end", "length", "peak_norm_score"]
    else:
        cols = ["chan_id", "spacecraft", "start", "end", "length", "class", "latency", "decision_latency", "peak_norm_score"]
    cols = [col for col in cols if col in d]
    table(d[cols].reset_index(drop=True), {"peak_norm_score": "%.2f"}, height=260)
    idx = showcase() or {}
    plot_chans = set(local_channels()) or {ch["chan_id"] for ch in idx.get("channels", [])}
    d = d[d.chan_id.isin(plot_chans)]
    if not len(d):
        st.caption("Plots need scores: the committed showcase covers 7 channels; local runs cover all.")
        return
    opts = [f"{r.chan_id} [{r.start}–{r.end}]" for r in d.itertuples()]
    pick = st.selectbox("Plot an example (channels with available scores)", opts, key=f"ev_pick_{m}_{kind}")
    row = d.iloc[opts.index(pick)]
    t = local_table(row.chan_id, [m]) if local_channels() else showcase_table(row.chan_id)
    if t is None or f"{m}_pred" not in t:
        st.caption("No scores for this channel/method.")
        return
    pad = max(300, int(row.length))
    rng = [max(0, int(row.start) - pad), min(len(t) - 1, int(row.end) + pad)]
    st.plotly_chart(timeline_figure(t, row.chan_id, [m], m, rng, f"{row.chan_id} · {kind.lower()[:-1]}"),
                    width="stretch", config=T.PLOT_CONFIG)


def page_replay():
    st.markdown("# Historical replay")
    st.markdown(f'<div class="replay-banner">{REPLAY_LABEL.upper()}</div>', unsafe_allow_html=True)
    st.markdown("Archived test samples arrive in order. Compare **strictly causal online alerts** (zero lookahead) "
                "against **Telemanom batch-dynamic alerts** (up to 69-sample batch delay), or inject synthetic faults "
                "to test real-time data-quality handling.")
    idx = showcase()
    if not idx:
        st.info("The replay uses the committed showcase (`reports/showcase/`), which is missing. "
                "Recreate it with `python -m src.cli showcase`.")
        return
    reason = {c["chan_id"]: c["reason"] for c in idx["channels"]}
    c1, c2, c3 = st.columns([2, 2, 2])
    chan = c1.selectbox("Channel", list(reason), key="rp_chan", format_func=lambda c: f"{c} · {reason[c]}")
    t = showcase_table(chan)
    avail = methods_available(t)
    pref = next((x for x in ("telemanom", "arx_ridge", "tcn", "lstm_dynamic", "lstm") if x in avail), avail[0])
    m = c2.selectbox("Detector", avail, index=avail.index(pref), format_func=lambda x: LABELS.get(x, x), key="rp_method")
    fault_mode = c3.selectbox(
        "Synthetic fault injection",
        ["None (real archived signal)", "Dropout (40 NaN steps)", "Noise burst (1.5σ)", "Step drift (+0.8)", "Flatline (120 steps)"],
        key="rp_fault",
    )
    n, step = len(t), 70
    key = f"rp_t_{chan}"
    if key not in st.session_state:
        st.session_state[key] = n // 3
    b = st.columns([1, 1, 1, 1, 2, 2])
    if b[0].button("⟲ Restart", key="rp_restart"):
        st.session_state[key] = min(n, 300)
    if b[1].button("+1 batch", key="rp_step"):
        st.session_state[key] = min(n, st.session_state[key] + step)
    if b[2].button("+10 batches", key="rp_step10"):
        st.session_state[key] = min(n, st.session_state[key] + 10 * step)
    play = b[3].button("▶ Play 15 s", key="rp_play")
    hindsight = b[4].toggle("Show hindsight labels", value=True, key="rp_labels")
    compare_causal = b[5].toggle("Overlay causal adaptive", value=True, key="rp_cmp_causal")
    st.slider("Samples received", 0, n, key=key, step=1)
    holder = st.empty()

    # Optional synthetic fault injection on archived telemetry (clearly labelled!)
    t_eff = t.copy()
    inj_note = None
    if fault_mode != "None (real archived signal)":
        inj_s = min(max(300, n // 4), max(0, n - 200))
        vals = t_eff["value"].to_numpy(dtype=np.float64)
        if fault_mode.startswith("Dropout"):
            corrupted = inject_dropout(vals, inj_s, 40)
            inj_note = f"SYNTHETIC FAULT: NaN dropout injected at [{inj_s}, {inj_s+40})"
        elif fault_mode.startswith("Noise"):
            corrupted = inject_noise_burst(vals, inj_s, 100, sigma=1.5, seed=42)
            inj_note = f"SYNTHETIC FAULT: 1.5σ noise burst injected at [{inj_s}, {inj_s+100})"
        elif fault_mode.startswith("Step"):
            corrupted = inject_step_drift(vals, inj_s, magnitude=0.8)
            inj_note = f"SYNTHETIC FAULT: +0.8 step drift injected from {inj_s}"
        else:
            corrupted = inject_flatline(vals, inj_s, 120)
            inj_note = f"SYNTHETIC FAULT: stuck-sensor flatline injected at [{inj_s}, {inj_s+120})"
        is_const = bool(np.nanstd(vals) < 1e-3)
        clean_v, qflags, _ = sanitize_telemetry_series(corrupted, max_impute_steps=20, flatline_limit=100, is_constant_channel=is_const)
        t_eff["value"] = corrupted
        # Report quality flags specific to the injected window (display/QA overlay only; scores remain precomputed)
        inj_flags = qflags[inj_s : min(n, inj_s + 160)]
        n_inj_bad = sum(1 for f in inj_flags if f != "ok")
        n_drop = sum(1 for f in inj_flags if f in ("imputed", "stale_dropout"))
        if fault_mode.startswith("Dropout"):
            inj_note += f" — Data-quality check flagged {n_drop} imputed/stale-dropout sample(s) (display overlay; scores precomputed)."
        else:
            inj_note += f" — Data-quality check flagged {n_inj_bad} sample(s) in window (display overlay; scores precomputed)."

    def render(tt: int):
        s = replay_state(t, m, tt, dyn_cfg())
        with holder.container():
            if inj_note:
                st.warning(inj_note)
            seen_v = t_eff["value"].to_numpy()[:tt]
            seen_x = t["timestep"].to_numpy()[:tt]
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.04)
            fig.add_trace(go.Scattergl(x=seen_x, y=seen_v, mode="lines", name="received telemetry",
                                       line=dict(color=T.TRACE, width=0.9)), row=1, col=1)
            if hindsight:
                add_bands(fig, [(a, min(e, tt - 1)) for a, e in runs_of(t["label"].to_numpy()) if a < tt],
                          T.LABEL, "labelled (hindsight)", 1, 0.25)
            add_bands(fig, runs_of(s.pred), COLORS.get(m, T.ACCENT), f"{SHORT.get(m, m)} alert", 1, 0.50)
            if compare_causal and f"{m}_causal_pred" in t.columns:
                c_pred = t[f"{m}_causal_pred"].to_numpy()[:tt]
                add_bands(fig, runs_of(c_pred), T.THRESH, "causal adaptive (0-lag)", 1, 0.35)
            fig.add_trace(go.Scattergl(x=seen_x, y=t[f"{m}_score"].to_numpy()[:tt], mode="lines", name="score",
                                       line=dict(color=COLORS.get(m, T.ACCENT), width=1)), row=2, col=1)
            if s.decided < tt:
                for row in (1, 2):
                    fig.add_vrect(x0=s.decided, x1=tt, fillcolor=T.MUTED, opacity=0.18, line_width=0, row=row, col=1,
                                  **({"annotation_text": "awaiting batch", "annotation_position": "top right"} if row == 1 else {}))
            fig.update_xaxes(range=[0, n], title_text="sample index", row=2, col=1)
            fig.update_layout(height=430, title=f"[{REPLAY_LABEL}] {chan} · {LABELS.get(m, m)} · {tt:,}/{n:,} samples")
            st.plotly_chart(fig, width="stretch", config=T.PLOT_CONFIG, key=f"rp_fig_{tt}_{fault_mode}")
            k = st.columns(3)
            k[0].metric("Samples received", f"{tt:,}")
            k[1].metric("Alerts raised", len(s.alerts))
            k[2].metric("False alarms (hindsight)", int((s.alerts.hindsight == "false alarm").sum()) if len(s.alerts) else 0)
            if len(s.alerts):
                table(s.alerts.rename(columns={"raised_at": "raised at sample", "delay": "delay (samples)"}))
            else:
                st.caption("No alerts yet.")

    if play:
        start = st.session_state[key]
        frames = list(range(start, n + 1, max(step, (n - start) // 30 or step)))[:31] or [n]
        for tt in frames:
            render(tt)
            time.sleep(0.4)
    else:
        render(st.session_state[key])


@st.cache_data(max_entries=8, show_spinner=False)
def _score(models_dir: str, method: str, chan: str, df: pd.DataFrame, handle_missing: bool = False):
    bundle = load_bundle(Path(models_dir), method, chan)
    arr, warns = frame_to_array(df, bundle.n_features, handle_missing=handle_missing)
    return detect(bundle, arr), warns


def model_sources() -> dict[str, Path]:
    out = {}
    if (SHOW_DIR / "models").exists():
        out["Showcase models (local)"] = SHOW_DIR / "models"
    if MODELS_DIR.exists():
        for d in sorted(MODELS_DIR.iterdir()):
            if d.is_dir() and any((d / m).exists() for m in TRAINABLE):
                out[f"Local run: {d.name}"] = d
    return out


def page_inference():
    st.markdown("# Inference with a saved model")
    st.markdown("Score a telemetry CSV with a detector saved at training time. Its scaler and threshold rule are "
                "reused, never refitted. " + DISCLAIMER)
    srcs = model_sources()
    if not srcs:
        st.info("No saved models on this machine (model weights are not committed). Create them with a run, e.g. "
                "`python -m src.cli all --config configs/telemanom_smoke.yaml` (about 2 minutes) or "
                "`python -m src.cli all --config configs/classical_v2.yaml` (~4 seconds!).")
        return
    c1, c2, c3 = st.columns(3)
    src = c1.selectbox("Models", list(srcs), key="inf_src")
    root = srcs[src]
    methods = [m for m in TRAINABLE if (root / m).exists()]
    pref = next((x for x in ("arx_ridge", "tcn", "telemanom", "sub_pca", "lstm") if x in methods), methods[0])
    m = c2.selectbox("Method", methods, index=methods.index(pref), format_func=lambda x: LABELS.get(x, x), key="inf_method")
    chans = sorted((p.name for p in (root / m).iterdir() if CHANNEL_ID.fullmatch(p.name)), key=chan_key)
    chan = c3.selectbox("Channel", chans, key="inf_chan")
    try:
        bundle = load_bundle(root, m, chan)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        return
    if bundle.calibration_warning():
        st.warning(bundle.calibration_warning())
    handle_missing = st.toggle("Graceful missing-data handling (causal forward-fill + quality report)", value=True, key="inf_miss")
    sample = showcase_table(chan)
    opts = (["Archived test segment of this channel (showcase)"] if sample is not None else []) + ["Upload CSV"]
    how = st.radio("Input", opts, horizontal=True, key="inf_how")
    cmd_cols = [f"cmd_{i}" for i in range(bundle.n_features - 1)]
    df = None
    if how == "Upload CSV":
        up = st.file_uploader("Telemetry CSV", type="csv", key="inf_upload")
        tmpl = pd.DataFrame({"value": [0.0] * 3, **{c: [0] * 3 for c in cmd_cols}})
        st.download_button("Download CSV template", tmpl.to_csv(index=False), "telemetry_template.csv")
        if up is not None:
            try:
                df = read_telemetry_csv(up)
            except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                st.error(f"Could not read the CSV: {exc}")
    else:
        df = sample[["value"] + [c for c in cmd_cols if c in sample]]
        st.download_button("Download this input as CSV", df.to_csv(index=False), f"{chan}_test_input.csv")
    if df is None:
        st.caption("Choose an input to score.")
        return
    try:
        with st.spinner("Scoring…"):
            out, warns = _score(str(root), m, chan, df, handle_missing=handle_missing)
        for w in warns:
            st.warning(w)
    except ValueError as exc:
        st.error(f"Invalid input: {exc}")
        return
    c = st.columns(3)
    c[0].metric("Samples scored", f"{int(out['scored'].sum()):,}")
    c[1].metric("Flagged samples", f"{int(out['is_anomaly'].sum()):,}")
    pred_runs = runs_of(out["is_anomaly"].to_numpy())
    c[2].metric("Flagged runs", len(pred_runs))
    show = pd.DataFrame({
        "timestep": out["timestep"], "value": out["value"], f"{m}_score": out["score"],
        f"{m}_pred": out["is_anomaly"], f"{m}_threshold": out["threshold"],
        "label": sample["label"] if (sample is not None and how != "Upload CSV") else 0,
    })
    st.plotly_chart(
        timeline_figure(show, chan, [m], m, title=f"{chan} · scored input" + (" (archived test segment)" if how != "Upload CSV" else "")),
        width="stretch", config=T.PLOT_CONFIG,
    )
    dl1, dl2 = st.columns(2)
    dl1.download_button("Download scored CSV", out.to_csv(index=False), f"{chan}_{m}_scores.csv")
    if pred_runs:
        s0, e0 = pred_runs[0]
        pk = float(np.nanmax(out["score"].to_numpy()[s0 : e0 + 1]))
        thr_seg = out["threshold"].to_numpy(dtype=float)[s0 : e0 + 1]
        thr_ref = float(np.nanmedian(thr_seg)) if np.isfinite(thr_seg).any() else np.nan
        ratio = pk / thr_ref if (np.isfinite(thr_ref) and thr_ref > 0) else 1.0
        inc0 = {"incident_id": f"{chan}-INC-001", "chan_id": chan, "start": s0, "end": e0, "raised_at": s0,
                "duration": e0 - s0 + 1, "peak_score": pk, "peak_ratio": ratio,
                "severity": classify_severity(ratio, e0 - s0 + 1), "data_quality_notes": warns}
        rep = explain_incident(inc0, show, method=m)
        dl2.download_button("Download top incident report (.md)", render_incident_markdown(rep), f"{chan}_INC_001.md")


def page_reproduce():
    st.markdown("# Reproduce")
    raw_ok = (NASA_RAW / "labeled_anomalies.csv").exists() and (
        any((NASA_RAW / "test").glob("*.npy")) if (NASA_RAW / "test").exists() else False
    )
    st.markdown(T.chips(
        ("NASA data: downloaded" if raw_ok else "NASA data: not downloaded", "source" if raw_ok else "missing"),
        (f"Local score tables: {len(local_channels())} channels", "local" if local_channels() else "missing"),
        ("Factorial benchmark: present" if bench()["factorial"] else "Factorial benchmark: missing",
         "report" if bench()["factorial"] else "missing"),
    ), unsafe_allow_html=True)
    st.markdown("The app never trains or downloads. Commands from the repository root:")
    st.code("""pip install -r requirements.txt
python -m src.cli download && python -m src.cli validate       # SHA-256 verified (~166 MB)
python -m pytest -q                                            # unit, causality, streaming, dashboard tests
python scripts/verify_artifacts.py                             # verify benchmark/README consistency

# v2 fast classical + linear + subspace baselines (~4 s CPU for all 81 channels)
python -m src.cli all --config configs/classical_v2.yaml

# v2 lightweight Causal Dilated TCN (3 seeds, ~6.4 min/seed on Apple MPS)
python -m src.cli all --config configs/tcn_v2.yaml
python -m src.cli all --config configs/tcn_v2_seed1.yaml
python -m src.cli all --config configs/tcn_v2_seed2.yaml

# Factorial benchmark (Detector x Decision Engine), resilience suite, showcase
python -m src.cli factorial
python -m src.cli resilience --run classical_v2 --method arx_ridge
python -m src.cli compare && python -m src.cli showcase
streamlit run app/dashboard.py""", language="bash")
    st.caption("Reference v1 runs (`full*`, `lstm_dynamic*`, `telemanom*`) are preserved untouched.")


def main():
    sb = st.sidebar
    sb.markdown('<div class="lab-brand">Telemetry Anomaly <span>Lab</span></div>'
                '<div class="muted">NASA SMAP &amp; MSL · v2 benchmark</div>', unsafe_allow_html=True)
    page = sb.radio("Navigate", PAGES, key="page")
    if sb.button("Reload files from disk"):
        st.cache_data.clear()
        st.rerun()
    sb.markdown("---")
    sb.caption(DISCLAIMER)
    {
        "Overview": page_overview,
        "Compare methods": page_compare,
        "Channel timeline": page_timeline,
        "Detections & errors": page_events,
        "Historical replay": page_replay,
        "Inference": page_inference,
        "Reproduce": page_reproduce,
    }[page]()


main()
