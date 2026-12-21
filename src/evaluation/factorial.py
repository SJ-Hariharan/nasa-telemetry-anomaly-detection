"""Factorial Disentanglement Benchmark: Detector Family × Decision Engine.

Decouples representation/scoring models from thresholding/post-processing rules so every
detector is compared fairly under identical causal and non-causal decision engines, evaluated
with:
- ESA-ADB operational metrics (Event F0.5, Alarming Precision, ADTQC, Premature Alarm Rate)
- TSB-AD threshold-free ranking metric (VUS-PR, plus PR-AUC and ROC-AUC)
- Local Affiliation metrics (Precision, Recall, F1)
- Unadjusted point & event metrics + detection/decision latency
- Diagnostic PA%K curve (K in {0, 10, 20, 50, 80, 100})
- Measured compute/latency/memory/artifact size on the local host

Also produces:
- Ablation 1: Step-by-step confound decomposition of v1's 0.733 vs 0.080 claim
- Ablation 2: Command-channel ablation (ARX-Ridge vs AR-Ridge by mission & anomaly class)
- Ablation 3: Leave-channels-out validation for causal_adaptive's k multiplier
"""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.loader import VALUE_COL, load_channel, load_labels
from src.evaluation.calibration import make_folds
from src.evaluation.metrics import event_counts, event_metrics, macro_auc, point_counts, point_metrics, threshold_free
from src.evaluation.modern_metrics import (
    affiliation_metrics,
    esa_adb_counts,
    esa_adb_metrics_from_counts,
    pa_k_counts,
    pa_k_metrics,
    vus_pr,
)
from src.models.causal_threshold import CausalAdaptiveConfig, causal_adaptive_hysteresis
from src.models.decision import DECISION_RULES, decide_with_rule
from src.models.dynamic_threshold import release_times
from src.models.lstm import smooth_errors
from src.models.persistence import load_bundle
from src.preprocessing.scaling import chronological_split_index
from src.utils.reproducibility import get_logger

log = get_logger("factorial")

# Map detector -> list of (run_name, seed) available for multi-seed evaluation
DETECTOR_RUNS: dict[str, list[tuple[str, int]]] = {
    "baseline": [("full", 42)],
    "robust_ewma": [("classical_v2", 42)],
    "isolation_forest": [("full", 42), ("full_seed1", 1), ("full_seed2", 2)],
    "sub_pca": [("classical_v2", 42)],
    "ar_ridge": [("classical_v2", 42)],
    "arx_ridge": [("classical_v2", 42)],
    "tcn": [("tcn_v2", 42), ("tcn_v2_seed1", 1), ("tcn_v2_seed2", 2)],
    "lstm": [("full", 42), ("full_seed1", 1), ("full_seed2", 2)],
    "telemanom": [("telemanom", 42), ("telemanom_seed1", 1), ("telemanom_seed2", 2)],
}

FORECASTERS = {"ar_ridge", "arx_ridge", "tcn", "lstm", "telemanom"}
# Detectors whose errors live naturally in benchmark [-1, 1] units (after multiplying by scaler.std)
BENCH_UNIT_DETECTORS = {"sub_pca", "ar_ridge", "arx_ridge", "tcn", "lstm", "telemanom"}
PA_KS = (0, 10, 20, 50, 80, 100)


def _extract_raw_series(
    detector: str,
    run_dir: Path,
    chan: str,
    raw_dir: Path,
    ch_info: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return ``(values, val_raw_err, test_raw_err, unit_scale, static_thr)`` for one channel.

    For forecasters, raw absolute residuals ``|value - forecast|`` are always recovered in
    benchmark ``[-1, 1]`` units so every smoothing/threshold rule is applied identically!
    """
    t = pd.read_parquet(run_dir / "scores" / f"{chan}.parquet")
    v_path = run_dir / "scores" / f"{chan}.val.parquet"
    v_df = pd.read_parquet(v_path) if v_path.exists() else None
    values = t["value"].to_numpy(dtype=np.float64)
    m_meta = ch_info["methods"].get(detector, {})
    static_thr = float(m_meta.get("threshold", np.nan))

    if detector in FORECASTERS and f"{detector}_forecast" in t.columns:
        test_raw = np.abs(values - t[f"{detector}_forecast"].to_numpy(dtype=np.float64))
        tr = load_channel(raw_dir, chan, "train")
        split = int(ch_info["split_idx"])
        if detector == "lstm" and np.isfinite(static_thr):
            # Reference LSTM was fitted with ValueScaler (z-units); convert its stored threshold
            # to benchmark [-1, 1] units so it matches |value - lstm_forecast| exactly.
            sd = float(tr[:split, VALUE_COL].std())
            if sd >= 1e-3:
                static_thr *= sd
        if v_df is not None and f"{detector}_forecast" in v_df.columns:
            v_vals = tr[split:, VALUE_COL].astype(np.float64)
            val_raw = np.abs(v_vals - v_df[f"{detector}_forecast"].to_numpy(dtype=np.float64))
        else:
            val_raw = v_df[f"{detector}_score"].to_numpy(dtype=np.float64) if (v_df is not None and f"{detector}_score" in v_df.columns) else np.empty(0)
        return values, val_raw, test_raw, 1.0, static_thr

    # Non-forecasters: read saved score directly; recover scaler.std for Sub-PCA if stored in z-units
    test_sc = t[f"{detector}_score"].to_numpy(dtype=np.float64)
    val_sc = v_df[f"{detector}_score"].to_numpy(dtype=np.float64) if (v_df is not None and f"{detector}_score" in v_df.columns) else np.empty(0)
    unit_scale = 1.0
    if detector == "sub_pca":
        # Recover exact scaler.std from fit split so Sub-PCA RMSE is in benchmark [-1, 1] units
        tr = load_channel(raw_dir, chan, "train")
        split = int(ch_info["split_idx"])
        std = float(tr[:split, VALUE_COL].std())
        unit_scale = std if std >= 1e-3 else 1.0
    return values, val_sc, test_sc, unit_scale, static_thr


def _score_for_rule(detector: str, rule: str, val_raw: np.ndarray, test_raw: np.ndarray, unit_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply consistent causal smoothing per decision rule (matching Telemanom conventions cleanly)."""
    if rule in ("static_raw", "static_matched"):
        if detector in FORECASTERS:
            span = 105 if detector == "telemanom" else 30
            wf = 250 if detector == "telemanom" else 0
            return smooth_errors(val_raw, span, wf), smooth_errors(test_raw, span, wf)
        return val_raw, test_raw
    if rule in ("causal_adaptive", "causal_evt"):
        # Strictly causal smoothing (warmup_fill=0!)
        return smooth_errors(val_raw * unit_scale, 60, 0), smooth_errors(test_raw * unit_scale, 60, 0)
    if rule == "telemanom_batch":
        return smooth_errors(val_raw * unit_scale, 105, 250), smooth_errors(test_raw * unit_scale, 105, 250)
    raise ValueError(f"Unknown rule {rule!r}")


def _static_threshold_for(detector: str, val_raw: np.ndarray, stored_thr: float) -> float:
    """Use the exact stored threshold when available; compute Q_0.995 on validation scores for telemanom."""
    if detector == "telemanom" or not np.isfinite(stored_thr):
        span = 30
        v_s = smooth_errors(val_raw, span, 0) if detector in FORECASTERS else val_raw
        ok = v_s[np.isfinite(v_s)]
        if ok.size == 0:
            return float(np.finfo(np.float32).eps)
        thr = float(np.quantile(ok, 0.995))
        return thr if thr > 0 else float(np.finfo(np.float32).eps)
    return float(stored_thr)


def _eval_one_run(
    detector: str,
    run_name: str,
    seed: int,
    rule: str,
    labels: pd.DataFrame,
    raw_dir: Path,
    reports_dir: Path,
    calibratable_set: set[str],
    compute_vus: bool = False,
) -> tuple[dict, dict, list[dict]]:
    """Evaluate one (detector, run, rule) across all 81 channels and the 59 calibratable subset."""
    run_dir = reports_dir / run_name
    summary = json.loads((run_dir / "training_summary.json").read_text())
    ch_map = {c["chan_id"]: c for c in summary["channels"]}
    use_floors = detector in BENCH_UNIT_DETECTORS

    def init_acc():
        return {
            "pc": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "ec": {"event_tp": 0, "event_fn": 0, "event_fp": 0, "latencies": [], "decision_latencies": []},
            "esa": {
                "event_tp": 0, "event_fn": 0, "event_fp": 0,
                "overlapping_run_total": 0, "premature_runs": 0,
                "adtqc_loc": [], "adtqc_dec": [],
            },
            "pak": {k: {"tp": 0, "fp": 0, "tn": 0, "fn": 0} for k in PA_KS},
            "aff_p": [], "aff_r": [], "aff_f1": [],
            "roc": [], "pr": [], "vus": [],
            "n_channels": 0,
        }

    acc_all = init_acc()
    acc_cal = init_acc()
    per_chan_rows: list[dict] = []

    for chan, row in labels.iterrows():
        ch_info = ch_map.get(chan)
        if ch_info is None:
            continue
        seqs = row.anomaly_sequences
        t_df = pd.read_parquet(run_dir / "scores" / f"{chan}.parquet", columns=["value", "label"])
        y = t_df["label"].to_numpy(dtype=np.int8)
        values, val_raw, test_raw, unit_scale, stored_thr = _extract_raw_series(detector, run_dir, chan, raw_dir, ch_info)

        # For static_raw / static_matched on telemanom, score with non-lookahead span=30 so it matches lstm
        if rule in ("static_raw", "static_matched") and detector == "telemanom":
            v_s = smooth_errors(val_raw, 30, 0)
            t_s = smooth_errors(test_raw, 30, 0)
        else:
            v_s, t_s = _score_for_rule(detector, rule, val_raw, test_raw, unit_scale)

        thr_val = _static_threshold_for(detector, val_raw, stored_thr)
        _, pred, _ = decide_with_rule(
            rule,
            t_s,
            values,
            threshold=thr_val,
            val_scores=v_s,
            unit_scale=1.0,  # already scaled in _score_for_rule!
            use_value_floors=use_floors,
        )
        rel = release_times(t_s) if rule == "telemanom_batch" else None

        pc = point_counts(y, pred)
        ec = event_counts(seqs, pred, release=rel)
        esa = esa_adb_counts(seqs, pred, release=rel)
        pak = pa_k_counts(y, pred, sequences=seqs, ks=PA_KS)
        aff = affiliation_metrics(seqs, pred, n=len(y))
        auc = threshold_free(y, t_s) if compute_vus else {"roc_auc": None, "pr_auc": None}
        vpr = vus_pr(y, t_s, max_buffer_size=100, n_steps=10, n_thresholds=200) if compute_vus else None

        targets = [acc_all]
        if chan in calibratable_set:
            targets.append(acc_cal)
        for acc in targets:
            acc["n_channels"] += 1
            for k in ("tp", "fp", "tn", "fn"):
                acc["pc"][k] += pc[k]
            for k in ("event_tp", "event_fn", "event_fp"):
                acc["ec"][k] += ec[k]
                acc["esa"][k] += esa[k]
            acc["ec"]["latencies"].extend(ec["latencies"])
            acc["ec"]["decision_latencies"].extend(ec["decision_latencies"])
            acc["esa"]["overlapping_run_total"] += esa["overlapping_run_total"]
            acc["esa"]["premature_runs"] += esa["premature_runs"]
            acc["esa"]["adtqc_loc"].extend(esa["adtqc_loc"])
            acc["esa"]["adtqc_dec"].extend(esa["adtqc_dec"])
            for k in PA_KS:
                for m_k in ("tp", "fp", "tn", "fn"):
                    acc["pak"][k][m_k] += pak[k][m_k]
            if aff["affiliation_f1"] is not None:
                acc["aff_p"].append(aff["affiliation_precision"])
                acc["aff_r"].append(aff["affiliation_recall"])
                acc["aff_f1"].append(aff["affiliation_f1"])
            if auc["roc_auc"] is not None:
                acc["roc"].append(auc["roc_auc"])
            if auc["pr_auc"] is not None:
                acc["pr"].append(auc["pr_auc"])
            if vpr is not None:
                acc["vus"].append(vpr)

        per_chan_rows.append({
            "chan_id": chan,
            "spacecraft": row.spacecraft,
            "classes": ",".join(row.classes),
            "event_tp": ec["event_tp"],
            "event_fn": ec["event_fn"],
            "event_fp": ec["event_fp"],
            "tp": pc["tp"],
            "fp": pc["fp"],
            "tn": pc["tn"],
            "fn": pc["fn"],
        })

    def finalize(acc: dict, subset_name: str) -> dict:
        pm = point_metrics(acc["pc"])
        em = event_metrics(acc["ec"])
        esam = esa_adb_metrics_from_counts(acc["esa"], beta=0.5)
        pakm = pa_k_metrics(acc["pak"])
        n_pts = pm["tp"] + pm["fp"] + pm["tn"] + pm["fn"]
        return {
            "detector": detector,
            "rule": rule,
            "run": run_name,
            "seed": seed,
            "subset": subset_name,
            "n_channels": acc["n_channels"],
            "event_f1": em["event_f1"],
            "event_precision": em["event_precision"],
            "event_recall": em["event_recall"],
            "event_tp": em["event_tp"],
            "event_fn": em["event_fn"],
            "event_fp": em["event_fp"],
            "false_alarms_per_10k": 1e4 * em["event_fp"] / n_pts if n_pts else 0.0,
            "point_f1": pm["f1"],
            "point_precision": pm["precision"],
            "point_recall": pm["recall"],
            "point_fpr": pm["fpr"],
            "median_latency": em["median_latency"],
            "median_decision_latency": em["median_decision_latency"],
            "event_f05": esam["event_f05"],
            "alarming_precision": esam["alarming_precision"],
            "premature_alarm_rate": esam["premature_alarm_rate"],
            "adtqc_localization": esam["adtqc_localization"],
            "adtqc_decision": esam["adtqc_decision"],
            "adtqc_decision_all": esam["adtqc_decision_all"],
            "affiliation_precision": float(np.mean(acc["aff_p"])) if acc["aff_p"] else None,
            "affiliation_recall": float(np.mean(acc["aff_r"])) if acc["aff_r"] else None,
            "affiliation_f1": float(np.mean(acc["aff_f1"])) if acc["aff_f1"] else None,
            "roc_auc_macro": macro_auc(acc["roc"])["mean"] if acc["roc"] else None,
            "pr_auc_macro": macro_auc(acc["pr"])["mean"] if acc["pr"] else None,
            "vus_pr_macro": macro_auc(acc["vus"])["mean"] if acc["vus"] else None,
            **{f"pa_{k}_f1": pakm[f"pa_{k}_f1"] for k in PA_KS},
        }

    return finalize(acc_all, "overall"), finalize(acc_cal, "calibratable"), per_chan_rows


def _profile_efficiency(raw_dir: Path, models_dir: Path, reports_dir: Path) -> list[dict]:
    """Measure real training time (from run summaries), inference latency, peak tracemalloc, and artifact size."""
    prof_chan = "P-1"
    test_raw = load_channel(raw_dir, prof_chan, "test")
    rows = []
    for det, runs in DETECTOR_RUNS.items():
        run_name, _ = runs[0]
        sum_path = reports_dir / run_name / "training_summary.json"
        if not sum_path.exists():
            continue
        summ = json.loads(sum_path.read_text())
        train_s = sum(
            float(c["methods"][det].get("seconds") or 0.0)
            for c in summ["channels"]
            if det in c["methods"] and c["methods"][det].get("status") == "ok"
        )
        m_dir = models_dir / run_name / det / prof_chan
        size_kb = (
            sum(f.stat().st_size for f in m_dir.rglob("*") if f.is_file()) / 1024.0
            if m_dir.exists()
            else 0.0
        )
        infer_us = None
        peak_mb = None
        if m_dir.exists():
            try:
                bundle = load_bundle(models_dir / run_name, det, prof_chan)
                arr_s = bundle.scaler.transform(test_raw)
                # Warm-up pass
                _ = bundle.detector.score(arr_s)
                tracemalloc.start()
                t0 = time.perf_counter()
                for _ in range(3):
                    _ = bundle.detector.score(arr_s)
                dt = (time.perf_counter() - t0) / 3.0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                infer_us = 1e6 * dt / len(test_raw)
                peak_mb = peak / (1024.0 * 1024.0)
            except Exception as exc:
                log.warning("Efficiency profile failed for %s/%s: %s", run_name, det, exc)
                if tracemalloc.is_tracing():
                    tracemalloc.stop()
        rows.append({
            "detector": det,
            "run": run_name,
            "train_seconds_81ch": round(train_s, 2),
            "infer_us_per_sample": round(infer_us, 2) if infer_us is not None else None,
            "peak_alloc_mb": round(peak_mb, 3) if peak_mb is not None else None,
            "model_size_kb_P1": round(size_kb, 1),
        })
    return rows


def _run_confound_ablation(labels: pd.DataFrame, raw_dir: Path, reports_dir: Path) -> list[dict]:
    """Step-by-step decomposition of v1's 0.733 vs 0.080 claim on seed-42 saved models."""
    full_sum = json.loads((reports_dir / "full" / "training_summary.json").read_text())
    ch_full = {c["chan_id"]: c for c in full_sum["channels"]}
    tele_sum = json.loads((reports_dir / "telemanom" / "training_summary.json").read_text())
    ch_tele = {c["chan_id"]: c for c in tele_sum["channels"]}

    configs = [
        ("1. Reference LSTM (span=30, static_raw)", "full", "lstm", 30, 0, "static_raw"),
        ("2. + causal persistence (span=30, static_matched)", "full", "lstm", 30, 0, "static_matched"),
        ("3. + causal adaptive IQR (span=30, warmup_fill=0)", "full", "lstm", 30, 0, "causal_adaptive"),
        ("4. + causal adaptive IQR (span=60, warmup_fill=0)", "full", "lstm", 60, 0, "causal_adaptive"),
        ("5. Reference LSTM + Telemanom batch (span=30, wf=0)", "full", "lstm", 30, 0, "telemanom_batch"),
        ("6. + smoothing span=105 (wf=0, telemanom_batch)", "full", "lstm", 105, 0, "telemanom_batch"),
        ("7. + warmup_fill=250 (exact v1 lstm_dynamic)", "full", "lstm", 105, 250, "telemanom_batch"),
        ("8. Telemanom-aligned LSTM (span=105, wf=250, batch)", "telemanom", "telemanom", 105, 250, "telemanom_batch"),
    ]
    rows = []
    for label, run_name, det, span, wf, rule in configs:
        run_dir = reports_dir / run_name
        ch_map = ch_full if run_name == "full" else ch_tele
        pc_tot = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
        ec_tot = {"event_tp": 0, "event_fn": 0, "event_fp": 0, "latencies": [], "decision_latencies": []}
        esa_tot = {"event_tp": 0, "event_fn": 0, "event_fp": 0, "overlapping_run_total": 0, "premature_runs": 0, "adtqc_loc": [], "adtqc_dec": []}
        for chan, row in labels.iterrows():
            values, val_raw, test_raw, _, stored_thr = _extract_raw_series(det, run_dir, chan, raw_dir, ch_map[chan])
            y = pd.read_parquet(run_dir / "scores" / f"{chan}.parquet", columns=["label"])["label"].to_numpy(dtype=np.int8)
            v_s = smooth_errors(val_raw, span, wf)
            t_s = smooth_errors(test_raw, span, wf)
            thr = float(stored_thr) if (rule in ("static_raw", "static_matched") and np.isfinite(stored_thr)) else float(np.quantile(v_s[np.isfinite(v_s)], 0.995)) if np.isfinite(v_s).any() else 1e-7
            _, pred, _ = decide_with_rule(rule, t_s, values, threshold=thr, val_scores=v_s, unit_scale=1.0, use_value_floors=True)
            rel = release_times(t_s) if rule == "telemanom_batch" else None
            pc = point_counts(y, pred)
            ec = event_counts(row.anomaly_sequences, pred, release=rel)
            esa = esa_adb_counts(row.anomaly_sequences, pred, release=rel)
            for k in pc_tot:
                pc_tot[k] += pc[k]
            for k in ("event_tp", "event_fn", "event_fp"):
                ec_tot[k] += ec[k]
                esa_tot[k] += esa[k]
            ec_tot["latencies"].extend(ec["latencies"])
            ec_tot["decision_latencies"].extend(ec["decision_latencies"])
            esa_tot["overlapping_run_total"] += esa["overlapping_run_total"]
            esa_tot["premature_runs"] += esa["premature_runs"]
            esa_tot["adtqc_loc"].extend(esa["adtqc_loc"])
            esa_tot["adtqc_dec"].extend(esa["adtqc_dec"])
        pm, em, esam = point_metrics(pc_tot), event_metrics(ec_tot), esa_adb_metrics_from_counts(esa_tot)
        rows.append({
            "step": label,
            "rule": rule,
            "span": span,
            "warmup_fill": wf,
            "event_f1": em["event_f1"],
            "event_f05": esam["event_f05"],
            "event_tp": em["event_tp"],
            "event_fp": em["event_fp"],
            "event_precision": em["event_precision"],
            "event_recall": em["event_recall"],
            "point_f1": pm["f1"],
            "alarming_precision": esam["alarming_precision"],
            "premature_alarm_rate": esam["premature_alarm_rate"],
            "adtqc_decision": esam["adtqc_decision"],
            "median_decision_latency": em["median_decision_latency"],
        })
    return rows


def _run_lco_causal_adaptive(labels: pd.DataFrame, raw_dir: Path, reports_dir: Path) -> dict:
    """5-fold stratified Leave-Channels-Out validation for causal_adaptive multiplier ``k``."""
    k_grid = (3.0, 4.0, 5.0, 6.0, 7.0, 9.0)
    out = {}
    for det in ("arx_ridge", "sub_pca", "tcn", "lstm"):
        run_name = DETECTOR_RUNS[det][0][0]
        run_dir = reports_dir / run_name
        if not (run_dir / "training_summary.json").exists():
            continue
        summ = json.loads((run_dir / "training_summary.json").read_text())
        ch_map = {c["chan_id"]: c for c in summ["channels"]}
        recs = []
        for chan, row in labels.iterrows():
            values, val_raw, test_raw, unit_scale, _ = _extract_raw_series(det, run_dir, chan, raw_dir, ch_map[chan])
            _, t_s = _score_for_rule(det, "causal_adaptive", val_raw, test_raw, unit_scale)
            y = pd.read_parquet(run_dir / "scores" / f"{chan}.parquet", columns=["label"])["label"].to_numpy(dtype=np.int8)
            recs.append({"chan_id": chan, "spacecraft": row.spacecraft, "values": values, "scores": t_s, "y": y, "seqs": row.anomaly_sequences})
        preds_by_k = {}
        for k_val in k_grid:
            cfg = CausalAdaptiveConfig(k=k_val)
            pairs = []
            for r in recs:
                p, _ = causal_adaptive_hysteresis(r["scores"], r["values"], cfg, use_value_floors=True)
                pairs.append(esa_adb_counts(r["seqs"], p))
            preds_by_k[k_val] = pairs
        folds = make_folds(recs, k=5, seed=0)
        chosen = []
        held = {}
        for f, fold in enumerate(folds):
            fset = set(fold)
            tr_idx = [i for i in range(len(recs)) if i not in fset]
            best_k, best_val = k_grid[0], -1.0
            for k_val in k_grid:
                tot = {"event_tp": 0, "event_fn": 0, "event_fp": 0, "overlapping_run_total": 0, "premature_runs": 0, "adtqc_loc": [], "adtqc_dec": []}
                for i in tr_idx:
                    c = preds_by_k[k_val][i]
                    for key in ("event_tp", "event_fn", "event_fp", "overlapping_run_total", "premature_runs"):
                        tot[key] += c[key]
                f05 = esa_adb_metrics_from_counts(tot, beta=0.5)["event_f05"]
                if f05 > best_val + 1e-12:
                    best_val, best_k = f05, k_val
            chosen.append({"fold": f, "k": best_k})
            for i in fold:
                held[i] = best_k

        def agg_idx(pair_fn):
            tot = {"event_tp": 0, "event_fn": 0, "event_fp": 0, "overlapping_run_total": 0, "premature_runs": 0, "adtqc_loc": [], "adtqc_dec": []}
            for i in range(len(recs)):
                c = pair_fn(i)
                for key in ("event_tp", "event_fn", "event_fp", "overlapping_run_total", "premature_runs"):
                    tot[key] += c[key]
                tot["adtqc_loc"].extend(c["adtqc_loc"])
                tot["adtqc_dec"].extend(c["adtqc_dec"])
            esam = esa_adb_metrics_from_counts(tot, beta=0.5)
            em = event_metrics(tot)
            return {
                "event_f05": esam["event_f05"],
                "event_f1": em["event_f1"],
                "event_tp": em["event_tp"],
                "event_fp": em["event_fp"],
                "alarming_precision": esam["alarming_precision"],
            }

        out[det] = {
            "chosen_k_per_fold": chosen,
            "default_k5": agg_idx(lambda i: preds_by_k[5.0][i]),
            "lco_selected": agg_idx(lambda i: preds_by_k[held[i]][i]),
        }
    return out


def run_factorial_benchmark(raw_dir: Path, reports_dir: Path, models_dir: Path, out_dir: Path) -> dict:
    """Execute the full Detector × Decision Engine factorial benchmark and write reports."""
    t0 = time.perf_counter()
    raw_dir, reports_dir, models_dir, out_dir = Path(raw_dir), Path(reports_dir), Path(models_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(raw_dir).set_index("chan_id", drop=False)

    # Same 59-channel calibratable subset defined by the reference 'full' run
    ref_pc = pd.read_csv(reports_dir / "full" / "per_channel.csv")
    cal_set = set(ref_pc.chan_id) - set(ref_pc.loc[~ref_pc.calibratable.astype(bool), "chan_id"])

    run_rows: list[dict] = []
    cmd_ablation_rows: list[dict] = []
    vus_by_detector: dict[str, dict[str, list[float]]] = {}

    for det, runs in DETECTOR_RUNS.items():
        avail_runs = [(rn, sd) for rn, sd in runs if (reports_dir / rn / "training_summary.json").exists()]
        if not avail_runs:
            log.warning("Skipping %s: no finished runs found", det)
            continue
        for rn, sd in avail_runs:
            for r_idx, rule in enumerate(DECISION_RULES):
                # Threshold-free VUS-PR / ROC-AUC / PR-AUC depend only on the score stream:
                # compute for static_raw (span 30/raw), causal_adaptive (causal EWMA-60), telemanom_batch (EWMA-105)
                do_vus = rule in ("static_raw", "causal_adaptive", "telemanom_batch")
                log.info("Evaluating %-16s | run=%-14s (seed=%2d) | rule=%-15s (vus=%s)", det, rn, sd, rule, do_vus)
                ov, cal, per_ch = _eval_one_run(det, rn, sd, rule, labels, raw_dir, reports_dir, cal_set, compute_vus=do_vus)
                run_rows.append(ov)
                run_rows.append(cal)
                if do_vus:
                    vus_by_detector.setdefault(det, {})[rule] = [ov["vus_pr_macro"], ov["pr_auc_macro"], ov["roc_auc_macro"]]
                if det in ("ar_ridge", "arx_ridge") and rule in ("causal_adaptive", "telemanom_batch"):
                    df_p = pd.DataFrame(per_ch)
                    for sc in ("all", "SMAP", "MSL"):
                        sub = df_p if sc == "all" else df_p[df_p.spacecraft == sc]
                        tp, fn, fp = int(sub.event_tp.sum()), int(sub.event_fn.sum()), int(sub.event_fp.sum())
                        em = event_metrics({"event_tp": tp, "event_fn": fn, "event_fp": fp})
                        cmd_ablation_rows.append({
                            "detector": det, "rule": rule, "scope": sc,
                            "event_f1": em["event_f1"], "event_precision": em["event_precision"],
                            "event_recall": em["event_recall"], "event_tp": tp, "event_fp": fp,
                        })

    df_runs = pd.DataFrame(run_rows)
    # Aggregate mean ± std over seeds for every (detector, rule, subset)
    metric_cols = [
        "event_f1", "event_precision", "event_recall", "event_tp", "event_fp", "false_alarms_per_10k",
        "point_f1", "point_precision", "point_recall", "point_fpr", "median_latency", "median_decision_latency",
        "event_f05", "alarming_precision", "premature_alarm_rate", "adtqc_localization", "adtqc_decision",
        "adtqc_decision_all", "affiliation_precision", "affiliation_recall", "affiliation_f1",
        "roc_auc_macro", "pr_auc_macro", "vus_pr_macro",
        *[f"pa_{k}_f1" for k in PA_KS],
    ]
    summary_rows = []
    for (det, rule, subset), g in df_runs.groupby(["detector", "rule", "subset"], sort=False):
        entry = {
            "detector": det,
            "rule": rule,
            "subset": subset,
            "n_seeds": int(g["seed"].nunique()),
            "n_channels": int(g["n_channels"].iloc[0]),
            "causal": rule != "telemanom_batch",
        }
        for col in metric_cols:
            vals = pd.to_numeric(g[col], errors="coerce").dropna()
            entry[f"{col}_mean"] = float(vals.mean()) if len(vals) else None
            entry[f"{col}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(entry)

    df_sum = pd.DataFrame(summary_rows)
    df_runs.to_csv(out_dir / "factorial_runs.csv", index=False)
    df_sum.to_csv(out_dir / "factorial_matrix.csv", index=False)

    # PA%K curve table (overall, seed-averaged)
    pak_rows = []
    for _, r in df_sum[df_sum.subset == "overall"].iterrows():
        for k in PA_KS:
            pak_rows.append({
                "detector": r["detector"],
                "rule": r["rule"],
                "k": int(k),
                "f1_mean": r[f"pa_{k}_f1_mean"],
                "f1_std": r[f"pa_{k}_f1_std"],
            })
    pd.DataFrame(pak_rows).to_csv(out_dir / "pa_k_curve.csv", index=False)

    log.info("Running confound decomposition ablation...")
    confound = _run_confound_ablation(labels, raw_dir, reports_dir)
    log.info("Running LCO validation for causal_adaptive k...")
    lco_causal = _run_lco_causal_adaptive(labels, raw_dir, reports_dir)
    log.info("Profiling M1 efficiency (train time, infer latency, peak alloc, model size)...")
    efficiency = _profile_efficiency(raw_dir, models_dir, reports_dir)

    pd.DataFrame(efficiency).to_csv(out_dir / "efficiency.csv", index=False)
    ablations = {
        "confound_decomposition": confound,
        "command_ablation": cmd_ablation_rows,
        "lco_causal_adaptive": lco_causal,
    }
    (out_dir / "ablations.json").write_text(json.dumps(ablations, indent=2, default=float))
    (out_dir / "efficiency.json").write_text(json.dumps(efficiency, indent=2, default=float))

    payload = {
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "detectors": [d for d in DETECTOR_RUNS if d in set(df_sum.detector)],
        "rules": list(DECISION_RULES),
        "bench_unit_detectors": sorted(BENCH_UNIT_DETECTORS),
        "summary": summary_rows,
        "efficiency": efficiency,
        "ablations": ablations,
    }
    (out_dir / "factorial_matrix.json").write_text(json.dumps(payload, indent=1, default=float))
    _write_factorial_markdown(out_dir, df_sum, efficiency, confound, cmd_ablation_rows, lco_causal)
    log.info("Factorial benchmark complete in %.1fs -> %s", payload["elapsed_seconds"], out_dir)
    return payload


def _fmt_pm(mean, std, fmt="{:.3f}", n_seeds=1) -> str:
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "—"
    if n_seeds > 1 and std is not None and np.isfinite(std):
        return f"{fmt.format(mean)} ± {fmt.format(std)}"
    return fmt.format(mean)


def _write_factorial_markdown(out_dir: Path, df_sum: pd.DataFrame, efficiency: list[dict], confound: list[dict], cmd_ab: list[dict], lco: dict) -> None:
    ov = df_sum[df_sum.subset == "overall"].copy()
    lines = [
        "# Factorial Benchmark: Detector Family × Decision Engine (NASA SMAP/MSL, 81 channels)",
        "",
        "Every metric is unadjusted (NO point-adjustment in headlines; `PA%0` shown separately as a diagnostic only).",
        "`causal_adaptive`, `causal_evt`, `static_raw`, and `static_matched` are **strictly causal** (zero future lookahead, immediate release).",
        "`telemanom_batch` uses published Telemanom batch windows (`±100` dilation, up to 69-sample batch delay).",
        "",
        "## Strictly Causal Leader (`causal_adaptive`, sorted by ESA Event F0.5)",
        "",
        "| Detector | Seeds | Event F0.5 | Event F1 | TP/104 | FP | Alarming P | ADTQC (dec) | VUS-PR | Affil F1 | Point F1 | Med dec lat |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    ca = ov[ov.rule == "causal_adaptive"].sort_values("event_f05_mean", ascending=False)
    for _, r in ca.iterrows():
        ns = int(r["n_seeds"])
        lines.append(
            f"| {r['detector']} | {ns} | {_fmt_pm(r['event_f05_mean'], r['event_f05_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['event_f1_mean'], r['event_f1_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['event_tp_mean'], r['event_tp_std'], '{:.0f}', ns)} | "
            f"{_fmt_pm(r['event_fp_mean'], r['event_fp_std'], '{:.0f}', ns)} | "
            f"{_fmt_pm(r['alarming_precision_mean'], r['alarming_precision_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['adtqc_decision_mean'], r['adtqc_decision_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['vus_pr_macro_mean'], r['vus_pr_macro_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['affiliation_f1_mean'], r['affiliation_f1_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['point_f1_mean'], r['point_f1_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['median_decision_latency_mean'], None, '{:.0f}')} |"
        )

    lines += [
        "",
        "## Non-Causal Batch Comparator (`telemanom_batch`, sorted by ESA Event F0.5)",
        "",
        "| Detector | Seeds | Event F0.5 | Event F1 | TP/104 | FP | Premature % | ADTQC (dec) | VUS-PR | Point F1 | Med dec lat |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    tb = ov[ov.rule == "telemanom_batch"].sort_values("event_f05_mean", ascending=False)
    for _, r in tb.iterrows():
        ns = int(r["n_seeds"])
        lines.append(
            f"| {r['detector']} | {ns} | {_fmt_pm(r['event_f05_mean'], r['event_f05_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['event_f1_mean'], r['event_f1_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['event_tp_mean'], r['event_tp_std'], '{:.0f}', ns)} | "
            f"{_fmt_pm(r['event_fp_mean'], r['event_fp_std'], '{:.0f}', ns)} | "
            f"{_fmt_pm(100.0 * r['premature_alarm_rate_mean'], None, '{:.1f}%')} | "
            f"{_fmt_pm(r['adtqc_decision_mean'], r['adtqc_decision_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['vus_pr_macro_mean'], r['vus_pr_macro_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['point_f1_mean'], r['point_f1_std'], n_seeds=ns)} | "
            f"{_fmt_pm(r['median_decision_latency_mean'], None, '{:.0f}')} |"
        )

    lines += [
        "",
        "## Ablation 1: Confound Decomposition (seed 42, same saved LSTM weights for rows 1–7)",
        "",
        "| Step | Event F1 | Event F0.5 | TP/104 | FP | Point F1 | Premature % | ADTQC (dec) | Med dec lat |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in confound:
        lines.append(
            f"| {c['step']} | {c['event_f1']:.3f} | {c['event_f05']:.3f} | {c['event_tp']} | {c['event_fp']} | "
            f"{c['point_f1']:.3f} | {100.0 * c['premature_alarm_rate']:.1f}% | {c['adtqc_decision']:.3f} | "
            f"{_fmt_pm(c['median_decision_latency'], None, '{:.0f}')} |"
        )

    lines += [
        "",
        "## Efficiency Profile (Apple M1, measured locally)",
        "",
        "| Detector | Train time (81 ch, s) | Infer (µs/sample) | Peak alloc (MB) | Model size P-1 (KB) |",
        "|---|---|---|---|---|",
    ]
    for e in efficiency:
        lines.append(
            f"| {e['detector']} | {e['train_seconds_81ch']:.2f} | "
            f"{_fmt_pm(e['infer_us_per_sample'], None, '{:.2f}')} | "
            f"{_fmt_pm(e['peak_alloc_mb'], None, '{:.3f}')} | "
            f"{e['model_size_kb_P1']:.1f} |"
        )

    if lco:
        lines += [
            "",
            "## Leave-Channels-Out Validation (`causal_adaptive` k multiplier, objective = Event F0.5)",
            "",
            "| Detector | Default k=5.0 F0.5 | LCO-selected F0.5 | Default F1 | LCO F1 | Chosen k per fold |",
            "|---|---|---|---|---|---|",
        ]
        for det, d in lco.items():
            ks = ", ".join(str(x["k"]) for x in d["chosen_k_per_fold"])
            lines.append(
                f"| {det} | {d['default_k5']['event_f05']:.3f} | {d['lco_selected']['event_f05']:.3f} | "
                f"{d['default_k5']['event_f1']:.3f} | {d['lco_selected']['event_f1']:.3f} | [{ks}] |"
            )

    (out_dir / "factorial_matrix.md").write_text("\n".join(lines) + "\n")
