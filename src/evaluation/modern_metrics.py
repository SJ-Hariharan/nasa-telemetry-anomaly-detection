"""Modern time-series anomaly detection evaluation metrics (no hidden point-adjustment).

Implements four complementary, primary-source metric families:
1. VUS-PR (Paparrizos et al., VLDB 2022 / TSB-AD NeurIPS 2024):
   Threshold-free Volume Under the Surface for Range Precision-Recall across buffer lengths.
2. PA%K (Kim et al., AAAI 2022):
   Diagnostic inflation curve showing point F1 when a true event is adjusted only if >= K% is hit.
   PA%0 = classical Point Adjustment (diagnostic ONLY, never headline); PA%100 = unadjusted point F1.
3. Affiliation Metrics (Huet et al., KDD 2022):
   Parameter-free local distance survival precision/recall/F1 inside each event's affiliation zone.
4. ESA-ADB Operational Metrics (Kotowski et al., arXiv:2406.17826, 2024-2025):
   Event-wise F0.5 (precision-weighted), Alarming Precision (penalizes fragmented duplicate alerts),
   and ADTQC (asymmetric timing quality curve penalizing premature and late/post-event detections).
"""
from __future__ import annotations

import numpy as np

from src.models.thresholds import runs


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b > 0 else 0.0


def _sequences_from_binary(y_true: np.ndarray) -> list[list[int]]:
    return [[s, e] for s, e in runs(y_true)]


def _sloped_labels(y_true: np.ndarray, buffer_size: int) -> np.ndarray:
    """Extend binary labels with linear trapezoid slopes of length ``buffer_size // 2``."""
    base = y_true.astype(np.float64, copy=True)
    slope_len = int(buffer_size // 2)
    if slope_len <= 0:
        return base
    n = base.size
    seqs = _sequences_from_binary(y_true)
    if not seqs:
        return base
    out = base.copy()
    ramp_left = np.arange(1, slope_len + 1, dtype=np.float64) / (slope_len + 1.0)
    ramp_right = ramp_left[::-1]
    for s, e in seqs:
        # Left slope before s: values rise from 1/(slope_len+1) to slope_len/(slope_len+1)
        ls = max(0, s - slope_len)
        if ls < s:
            vals = ramp_left[slope_len - (s - ls) :]
            out[ls:s] = np.maximum(out[ls:s], vals)
        # Right slope after e: values fall from slope_len/(slope_len+1) to 1/(slope_len+1)
        re = min(n, e + 1 + slope_len)
        if e + 1 < re:
            vals = ramp_right[: re - (e + 1)]
            out[e + 1 : re] = np.maximum(out[e + 1 : re], vals)
    return np.clip(out, 0.0, 1.0)


def range_pr_auc_score(
    y_true: np.ndarray,
    scores: np.ndarray,
    buffer_size: int = 0,
    n_thresholds: int = 200,
) -> float | None:
    """Range-adjusted step-wise PR-AUC (Average Precision) for one buffer size.

    Fixes two subtle pitfalls common in naive implementations:
    - Uses step-wise Average Precision integration ``sum (R_i - R_{i-1}) * P_i`` over strictly
      distinct thresholds (NO linear trapezoid from ``(0, 1)``), so a constant all-zero score
      stream evaluates to the base prevalence rather than ~0.55.
    - Normalizes soft TP against ``sum(y_buf)`` (NOT unbuffered ``sum(y_true)``), so buffer-slope
      hits outside true events never become free recall credit above 1.0.

    NaN/Inf score positions (warm-up) are excluded consistently with ``threshold_free``.
    Returns ``None`` if only one class is present among finite positions.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int8)
    ok = np.isfinite(s)
    if not ok.any():
        return None
    y_ok = y[ok]
    s_ok = np.clip(s[ok], -1e12, 1e12)
    if y_ok.size == 0 or y_ok.min() == y_ok.max():
        return None

    y_buf = _sloped_labels(y_ok, buffer_size)
    buf_sum = float(y_buf.sum())
    if buf_sum <= 0:
        return None
    seqs = _sequences_from_binary(y_ok)
    n_seqs = len(seqs)

    # Sort descending and keep indices at the END of each tie block (exact AP handling of ties!)
    order = np.argsort(-s_ok, kind="mergesort")
    s_desc = s_ok[order]
    y_buf_desc = y_buf[order]
    cum_tp = np.cumsum(y_buf_desc)

    distinct_ends = np.flatnonzero(np.diff(s_desc) != 0)
    all_ends = np.append(distinct_ends, s_desc.size - 1)
    if n_thresholds is not None and all_ends.size > n_thresholds:
        # Subsample evenly across distinct thresholds while always including the final endpoint
        pick = np.unique(np.round(np.linspace(0, all_ends.size - 1, n_thresholds)).astype(int))
        ends = all_ends[pick]
    else:
        ends = all_ends

    event_max = np.array([s_ok[a : b + 1].max() for a, b in seqs], dtype=np.float64)

    ap = 0.0
    prev_rec = 0.0
    for idx in ends:
        thr = float(s_desc[idx])
        tp_soft = float(cum_tp[idx])
        pred_pos = float(idx + 1)
        prec = tp_soft / pred_pos if pred_pos > 0 else 0.0
        exist = float(np.sum(event_max >= thr)) / float(n_seqs) if n_seqs > 0 else 0.0
        # For buffer_size=0, exist=1 at recall=1 and soft recall equals exact binary recall.
        # For buffer_size>0, scale by sqrt/exact existence so buffer-only hits get 0 recall.
        rec = (tp_soft / buf_sum) * (1.0 if buffer_size <= 0 else exist)
        if rec > prev_rec:
            ap += (rec - prev_rec) * prec
            prev_rec = rec
    return float(np.clip(ap, 0.0, 1.0))


def vus_pr(
    y_true: np.ndarray,
    scores: np.ndarray,
    max_buffer_size: int = 100,
    n_steps: int = 10,
    n_thresholds: int = 200,
) -> float | None:
    """Volume Under the Surface for Precision-Recall (Paparrizos et al., VLDB 2022).

    Integrates step-wise ``range_pr_auc_score`` across buffer lengths ``0..max_buffer_size``.
    Warm-up NaNs are excluded. Returns ``None`` when only one class exists.
    """
    if max_buffer_size <= 0 or n_steps <= 1:
        return range_pr_auc_score(y_true, scores, buffer_size=max(0, int(max_buffer_size)), n_thresholds=n_thresholds)
    buffers = np.linspace(0, max_buffer_size, n_steps)
    vals = []
    for b in buffers:
        v = range_pr_auc_score(y_true, scores, buffer_size=int(round(b)), n_thresholds=n_thresholds)
        if v is None:
            return None
        vals.append(v)
    area = float(np.trapezoid(np.asarray(vals, dtype=np.float64), buffers) / float(max_buffer_size))
    return float(np.clip(area, 0.0, 1.0))


def pa_k_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sequences: list[list[int]] | None = None,
    ks: tuple[int, ...] = (0, 10, 20, 50, 80, 100),
) -> dict[int, dict[str, int]]:
    """Per-K confusion counts for PA%K (Kim et al., AAAI 2022).

    For each K in ``ks``: a ground-truth event [s, e] is point-adjusted to all-1 predicted iff
    the fraction of predicted points inside [s, e] is >= K/100 (for K=0: >= 1 predicted point).
    Note: K=0 is classical Point Adjustment (shown STRICTLY as an inflation diagnostic);
    K=100 equals unadjusted point-wise counts.
    """
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: {yt.shape} vs {yp.shape}")
    seqs = sequences if sequences is not None else _sequences_from_binary(yt)
    out: dict[int, dict[str, int]] = {}
    for k in ks:
        adj = yp.copy()
        for s, e in seqs:
            seg = yp[s : e + 1]
            if k == 0:
                hit = bool(seg.any())
            elif k >= 100:
                hit = False  # leaves original predictions untouched -> exact unadjusted point counts
            else:
                hit = float(seg.mean()) >= (float(k) / 100.0)
            if hit:
                adj[s : e + 1] = True
        out[int(k)] = {
            "tp": int((yt & adj).sum()),
            "fp": int((~yt & adj).sum()),
            "tn": int((~yt & ~adj).sum()),
            "fn": int((yt & ~adj).sum()),
        }
    return out


def pa_k_metrics(counts_by_k: dict[int, dict[str, int]]) -> dict[str, float]:
    """Compute precision/recall/F1 dict from ``pa_k_counts`` (single-channel or summed micro)."""
    out: dict[str, float] = {}
    for k, c in counts_by_k.items():
        p = _safe_div(c["tp"], c["tp"] + c["fp"])
        r = _safe_div(c["tp"], c["tp"] + c["fn"])
        f1 = _safe_div(2.0 * p * r, p + r)
        out[f"pa_{k}_precision"] = p
        out[f"pa_{k}_recall"] = r
        out[f"pa_{k}_f1"] = f1
    return out


def pa_k_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sequences: list[list[int]] | None = None,
    ks: tuple[int, ...] = (0, 10, 20, 50, 80, 100),
) -> dict[str, float]:
    """Convenience wrapper returning PA%K precision/recall/F1 for one channel."""
    return pa_k_metrics(pa_k_counts(y_true, y_pred, sequences, ks))


def affiliation_metrics(
    sequences: list[list[int]],
    y_pred: np.ndarray,
    n: int | None = None,
) -> dict[str, float | None]:
    """Local affiliation precision, recall, and F1 (Huet et al., KDD 2022).

    Partitions [0, n-1] into affiliation zones via midpoints between consecutive ground-truth
    events and compares distances against a uniform random reference inside each zone.
    Returns ``None`` values if there are no ground-truth events.
    """
    yp = np.asarray(y_pred, dtype=bool)
    total_len = int(n if n is not None else yp.size)
    if not sequences or total_len <= 0:
        return {"affiliation_precision": None, "affiliation_recall": None, "affiliation_f1": None}

    seqs = sorted(([int(s), int(e)] for s, e in sequences), key=lambda x: x[0])
    m = len(seqs)
    pred_idx = np.flatnonzero(yp)

    # Continuous interval boundaries: point i occupies [i - 0.5, i + 0.5]
    zones: list[tuple[float, float]] = []
    for j in range(m):
        a = -0.5 if j == 0 else 0.5 * (seqs[j - 1][1] + seqs[j][0])
        b = (total_len - 0.5) if j == m - 1 else 0.5 * (seqs[j][1] + seqs[j + 1][0])
        zones.append((a, b))

    prec_scores: list[float] = []
    rec_scores: list[float] = []
    for (s, e), (z_a, z_b) in zip(seqs, zones):
        gt_a, gt_b = s - 0.5, e + 0.5
        outside_len = max(0.0, (gt_a - z_a) + (z_b - gt_b))
        zone_len = max(1e-9, z_b - z_a)

        # Predicted points falling inside this event's zone
        in_zone = pred_idx[(pred_idx >= z_a) & (pred_idx < z_b)]
        if in_zone.size == 0:
            rec_scores.append(0.0)
            continue

        # Precision: average survival probability of predicted points in Z_j w.r.t. [gt_a, gt_b]
        p_vals = np.ones(in_zone.size, dtype=np.float64)
        left_mask = in_zone < s
        right_mask = in_zone > e
        if outside_len > 0:
            if left_mask.any():
                d = (s - in_zone[left_mask]).astype(np.float64)
                p_vals[left_mask] = 1.0 - (np.minimum(d, gt_a - z_a) + np.minimum(d, z_b - gt_b)) / outside_len
            if right_mask.any():
                d = (in_zone[right_mask] - e).astype(np.float64)
                p_vals[right_mask] = 1.0 - (np.minimum(d, gt_a - z_a) + np.minimum(d, z_b - gt_b)) / outside_len
        prec_scores.append(float(np.clip(p_vals, 0.0, 1.0).mean()))

        # Recall: average survival probability from each GT point u in [s, e] to closest pred in Z_j
        gt_pts = np.arange(s, e + 1, dtype=np.float64)
        # Distance from each gt point to nearest predicted point in Z_j (in_zone is sorted!)
        pos = np.searchsorted(in_zone, gt_pts)
        d_min = np.full(gt_pts.size, np.inf, dtype=np.float64)
        has_right = pos < in_zone.size
        has_left = pos > 0
        if has_right.any():
            d_min[has_right] = np.minimum(d_min[has_right], np.abs(in_zone[pos[has_right]] - gt_pts[has_right]))
        if has_left.any():
            d_min[has_left] = np.minimum(d_min[has_left], np.abs(gt_pts[has_left] - in_zone[pos[has_left] - 1]))
        r_vals = np.ones(gt_pts.size, dtype=np.float64)
        nz = d_min > 0
        if nz.any():
            du = d_min[nz]
            u = gt_pts[nz]
            r_vals[nz] = 1.0 - (np.minimum(du, u - z_a) + np.minimum(du, z_b - u)) / zone_len
        rec_scores.append(float(np.clip(r_vals, 0.0, 1.0).mean()))

    aff_r = float(np.mean(rec_scores)) if rec_scores else 0.0
    aff_p = float(np.mean(prec_scores)) if prec_scores else 0.0
    aff_f1 = _safe_div(2.0 * aff_p * aff_r, aff_p + aff_r)
    return {
        "affiliation_precision": aff_p,
        "affiliation_recall": aff_r,
        "affiliation_f1": aff_f1,
    }


def _adtqc_score(delta: float, event_len: int) -> float:
    """Asymmetric Anomaly Detection Timing Quality Curve value in [0, 1].

    delta = alert_time - true_event_start.
    * Early/premature (delta < 0): steep exponential decay (penalizes backward dilation).
    * On-time/late (0 <= delta <= L): smooth quadratic decay from 1.0.
    * After event ended (delta > L): 0.0 (alert arrived after the anomaly was already over).
    """
    L = float(max(1, event_len))
    if delta < 0:
        cutoff = max(0.5 * L, 50.0)
        if delta < -cutoff:
            return 0.0
        scale = max(0.1 * L, 10.0)
        return float(np.exp(delta / scale))
    if delta > L:
        return 0.0
    scale = max(0.25 * L, 10.0)
    return float(1.0 / (1.0 + (delta / scale) ** 2))


def esa_adb_counts(
    sequences: list[list[int]],
    y_pred: np.ndarray,
    release: np.ndarray | None = None,
) -> dict:
    """Raw per-channel counts for ESA-ADB operational metrics (supports exact micro aggregation)."""
    yp = np.asarray(y_pred, dtype=bool)
    pred_runs = runs(yp)
    truth = np.zeros(yp.size, dtype=bool)
    event_tp = 0
    event_fn = 0
    overlapping_run_total = 0
    premature_runs = 0
    adtqc_loc: list[float] = []
    adtqc_dec: list[float] = []

    for s, e in sequences:
        s, e = int(s), int(e)
        truth[s : e + 1] = True
        length = e - s + 1
        hits = np.flatnonzero(yp[s : e + 1])
        overlapping = [(rs, re) for rs, re in pred_runs if re >= s and rs <= e]
        if hits.size and overlapping:
            event_tp += 1
            overlapping_run_total += len(overlapping)
            earliest_start = min(rs for rs, _ in overlapping)
            if earliest_start < s:
                premature_runs += 1
            adtqc_loc.append(_adtqc_score(float(earliest_start - s), length))
            if release is not None:
                first_hit_idx = s + int(hits[0])
                t_rel = int(release[first_hit_idx])
                adtqc_dec.append(_adtqc_score(float(t_rel - s), length))
            else:
                adtqc_dec.append(_adtqc_score(float(earliest_start - s), length))
        else:
            event_fn += 1

    event_fp = sum(1 for rs, re in pred_runs if not truth[rs : re + 1].any())
    return {
        "event_tp": event_tp,
        "event_fn": event_fn,
        "event_fp": event_fp,
        "overlapping_run_total": overlapping_run_total,
        "premature_runs": premature_runs,
        "adtqc_loc": adtqc_loc,
        "adtqc_dec": adtqc_dec,
    }


def esa_adb_metrics_from_counts(c: dict, beta: float = 0.5) -> dict[str, float | None]:
    """Compute ESA-ADB metrics from single-channel or micro-aggregated ``esa_adb_counts``."""
    tp, fn, fp = c["event_tp"], c["event_fn"], c["event_fp"]
    p = _safe_div(tp, tp + fp)
    r = _safe_div(tp, tp + fn)
    b2 = beta * beta
    f_beta = _safe_div((1.0 + b2) * p * r, b2 * p + r)
    n_events = tp + fn
    alarming_prec = _safe_div(tp, c["overlapping_run_total"]) if c["overlapping_run_total"] > 0 else 0.0
    premature_rate = _safe_div(c["premature_runs"], tp) if tp > 0 else 0.0
    loc_vals = c.get("adtqc_loc", [])
    dec_vals = c.get("adtqc_dec", [])
    return {
        "event_f05": f_beta,
        "alarming_precision": alarming_prec,
        "premature_alarm_rate": premature_rate,
        "adtqc_localization": float(np.mean(loc_vals)) if loc_vals else 0.0,
        "adtqc_decision": float(np.mean(dec_vals)) if dec_vals else 0.0,
        "adtqc_decision_all": _safe_div(float(np.sum(dec_vals)), float(n_events)),
        "adtqc_localization_all": _safe_div(float(np.sum(loc_vals)), float(n_events)),
    }


def esa_adb_metrics(
    sequences: list[list[int]],
    y_pred: np.ndarray,
    release: np.ndarray | None = None,
    beta: float = 0.5,
) -> dict[str, float | None]:
    """Convenience wrapper computing ESA-ADB operational metrics for one channel."""
    return esa_adb_metrics_from_counts(esa_adb_counts(sequences, y_pred, release=release), beta=beta)
