"""Build the small committed artifact the app uses on a fresh clone (no data download, no training).

    python -m src.cli showcase        ->  reports/showcase/{index.json, channels/<chan>.parquet, models/...}

Contents: for a handful of channels, the archived test telemetry, labels and every method's scores, thresholds and
predictions from the seed-42 runs; plus saved telemanom and reference-LSTM models for two channels so the inference
page works offline. Channels are picked by a fixed rule (below), written to index.json with the reason - they
illustrate outcomes and are NOT a representative sample; the benchmark tables cover all 81 channels.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import load_channel
from src.models.causal_threshold import causal_adaptive_hysteresis
from src.models.lstm import smooth_errors
from src.utils.config import resolve_path
from src.utils.reproducibility import get_logger

log = get_logger("showcase")
SOURCES = {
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
FORECASTERS = {"ar_ridge", "arx_ridge", "tcn", "lstm", "telemanom"}
CAUSAL_SHOWCASE_METHODS = ("arx_ridge", "tcn", "lstm", "sub_pca")
MODEL_METHODS = {
    "telemanom": "telemanom",
    "lstm": "full",
    "arx_ridge": "classical_v2",
    "sub_pca": "classical_v2",
    "tcn": "tcn_v2",
}   # method -> run whose saved models are copied locally (gitignored)
N_MODEL_CHANNELS = 2


def _per_channel(reports: Path, run: str, method: str) -> pd.DataFrame:
    pc = pd.read_csv(reports / run / "per_channel.csv")
    return pc[pc.method == method].set_index("chan_id")


def select_channels(reports: Path, primary: str = "telemanom") -> list[dict]:
    """Fixed rule: SMAP+MSL clean detections, the primary method's misses and false alarms, and the reference LSTM's
    worst false-alarm channels. Ties broken by channel id."""
    p = _per_channel(reports, SOURCES[primary], primary).reset_index().sort_values("chan_id")
    ref = _per_channel(reports, "full", "lstm").reset_index().sort_values("chan_id")
    picks: list[dict] = []

    def add(df, reason, k):
        for c in df["chan_id"]:
            if len([x for x in picks if x["reason"] == reason]) >= k:
                break
            if c not in {x["chan_id"] for x in picks}:
                picks.append({"chan_id": c, "reason": reason})

    for sc in ("SMAP", "MSL"):
        clean = p[(p.spacecraft == sc) & (p.event_fp == 0) & (p.event_tp > 0)].sort_values("event_tp", ascending=False, kind="stable")
        add(clean, f"{primary}: detected, no false alarm ({sc})", 1)
    add(p[p.event_fn > 0].sort_values("event_fn", ascending=False, kind="stable"), f"{primary}: missed event(s)", 2)
    add(p[p.event_fp > 0].sort_values("event_fp", ascending=False, kind="stable"), f"{primary}: false alarm(s)", 1)
    add(ref.sort_values("event_fp", ascending=False, kind="stable"), "reference lstm: most false alarms", 2)
    return picks


def build_showcase(cfg: dict, out: Path | None = None) -> Path:
    reports = resolve_path(cfg["output"]["reports_dir"])
    models = resolve_path(cfg["output"]["models_dir"])
    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    out = out or reports.parent / "showcase"
    if out.exists():
        shutil.rmtree(out)
    (out / "channels").mkdir(parents=True)
    methods = [m for m, r in SOURCES.items() if (reports / r / "metrics.json").exists()]
    primary = next(m for m in ("telemanom", "lstm_dynamic", "lstm") if m in methods)
    picks = select_channels(reports, primary)
    thresholds, dyn_cfg = {}, None
    for pick in picks:
        chan = pick["chan_id"]
        test = load_channel(raw_dir, chan, "test")
        t = pd.DataFrame({"timestep": np.arange(len(test)), "value": test[:, 0].astype(np.float32)})
        for m in methods:
            run = SOURCES[m]
            s = pd.read_parquet(reports / run / "scores" / f"{chan}.parquet")
            if "label" not in t:
                t["label"] = s["label"].astype(np.int8)
            t[f"{m}_score"] = s[f"{m}_score"].astype(np.float32)
            t[f"{m}_pred"] = s[f"{m}_pred"].astype(np.int8)
            if f"{m}_threshold" in s:
                t[f"{m}_threshold"] = s[f"{m}_threshold"].astype(np.float32)
            if f"{m}_forecast" in s:
                t[f"{m}_forecast"] = s[f"{m}_forecast"].astype(np.float32)
            # Precompute strictly causal adaptive predictions for offline fresh-clone comparison
            if m in CAUSAL_SHOWCASE_METHODS:
                vals = test[:, 0].astype(np.float64)
                if m in FORECASTERS and f"{m}_forecast" in s:
                    raw_err = np.abs(vals - s[f"{m}_forecast"].to_numpy(dtype=np.float64))
                    sc_causal = smooth_errors(raw_err, 60, 0)
                else:
                    raw_s = s[f"{m}_score"].to_numpy(dtype=np.float64)
                    # Scale Sub-PCA back to benchmark units using fit std if available
                    scale = 1.0
                    if m == "sub_pca":
                        sp_idx = info[chan].get("split_idx")
                        tr_arr = load_channel(raw_dir, chan, "train")
                        if sp_idx is None:
                            sp_idx = int(round(len(tr_arr) * 0.8))
                        sd = float(tr_arr[: int(sp_idx), 0].std())
                        scale = sd if sd >= 1e-3 else 1.0
                    sc_causal = smooth_errors(raw_s * scale, 60, 0)
                c_pred, c_thr = causal_adaptive_hysteresis(sc_causal, vals, use_value_floors=True)
                t[f"{m}_causal_score"] = sc_causal.astype(np.float32)
                t[f"{m}_causal_pred"] = c_pred.astype(np.int8)
                t[f"{m}_causal_threshold"] = c_thr.astype(np.float32)
            info = {c["chan_id"]: c for c in json.loads((reports / run / "training_summary.json").read_text())["channels"]}
            thresholds.setdefault(chan, {})[m] = {"threshold": info[chan]["methods"][m]["threshold"],
                                                  "calibratable": info[chan]["methods"][m].get("calibratable")}
            if m in ("telemanom", "lstm_dynamic") and dyn_cfg is None:
                dyn_cfg = json.loads((reports / run / "config_used.json").read_text()).get("dynamic_threshold")
        for i in range(test.shape[1] - 1):           # command flags, so the inference sample is the real input
            t[f"cmd_{i}"] = test[:, i + 1].astype(np.int8)
        t.to_parquet(out / "channels" / f"{chan}.parquet", index=False, compression="zstd")
        pick.update(spacecraft=str(_per_channel(reports, "full", "lstm").loc[chan, "spacecraft"]), n=len(t),
                    n_commands=test.shape[1] - 1)
    model_chans = []
    def calibrated(c):
        return all(v.get("calibratable") is not False for v in thresholds[c].values())

    for sc in ("SMAP", "MSL"):                       # one calibratable channel per mission with committed models
        c = next((p["chan_id"] for p in picks if p["spacecraft"] == sc and calibrated(p["chan_id"])), None)
        if c:
            model_chans.append(c)
    for m, run in MODEL_METHODS.items():
        for c in model_chans[:N_MODEL_CHANNELS]:
            src = models / run / m / c
            if src.exists():
                shutil.copytree(src, out / "models" / m / c)
    index = {"note": "Channels chosen by a fixed rule to illustrate outcomes; NOT a representative sample.",
             "sources": {m: SOURCES[m] for m in methods}, "channels": picks, "thresholds": thresholds,
             "dynamic_threshold": dyn_cfg, "model_channels": model_chans[:N_MODEL_CHANNELS],
             "model_runs": {m: r for m, r in MODEL_METHODS.items() if m in methods}}
    (out / "index.json").write_text(json.dumps(index, indent=1, default=float))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    log.info("Showcase: %d channels, %.1f MB in reports/%s", len(picks), size / 1e6, out.name)
    return out
