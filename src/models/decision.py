"""Turn detector scores into yes/no predictions - one function shared by training, inference and replay.

Two threshold modes:
* ``static``  (baseline, isolation_forest, lstm): one per-channel threshold calibrated on the validation part of
  the train file (``src.models.thresholds``).
* ``dynamic`` (telemanom, lstm_dynamic): Telemanom's label-free nonparametric threshold computed from the smoothed
  errors of the series being judged (``src.models.dynamic_threshold``). Scores are converted to benchmark units
  first (``unit_scale`` = the scaler's std) because the method has absolute 0.05 rules defined in those units.
"""
from __future__ import annotations

import numpy as np

from src.models.causal_threshold import (causal_adaptive_hysteresis, causal_evt_dspot,
                                          static_matched_hysteresis)
from src.models.dynamic_threshold import dynamic_threshold
from src.models.thresholds import apply_threshold

DYNAMIC_METHODS = ("telemanom", "lstm_dynamic")
DECISION_RULES = ("static_raw", "static_matched", "causal_adaptive", "causal_evt", "telemanom_batch")


def threshold_mode(method: str) -> str:
    return "dynamic" if method in DYNAMIC_METHODS else "static"


def postprocess(pred: np.ndarray, post: dict | None) -> np.ndarray:
    post = post or {}
    return apply_threshold(np.asarray(pred, dtype=np.float64), 0.5, post.get("min_event_length", 1),
                           post.get("merge_gap", 0))


def decide(method: str, scores: np.ndarray, raw_values: np.ndarray, *, threshold: float | None = None,
           unit_scale: float = 1.0, post: dict | None = None, dynamic_cfg: dict | None = None,
           decided_until: int | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (decision_scores, predictions, per-position threshold).

    For static methods ``decision_scores`` are the scores unchanged and the threshold is constant. For dynamic
    methods the scores are expressed in benchmark units and the threshold is the window epsilon (NaN = warm-up).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if threshold_mode(method) == "static":
        if threshold is None:
            raise ValueError(f"{method} needs a calibrated threshold")
        post = post or {}
        pred = apply_threshold(scores, threshold, post.get("min_event_length", 1), post.get("merge_gap", 0))
        return scores, pred, np.full(scores.shape, float(threshold))
    s = scores * float(unit_scale)
    pred, eps = dynamic_threshold(s, raw_values, dynamic_cfg, decided_until=decided_until)
    return s, postprocess(pred, post), eps


def decide_with_rule(
    rule: str,
    scores: np.ndarray,
    raw_values: np.ndarray,
    *,
    threshold: float | None = None,
    val_scores: np.ndarray | None = None,
    unit_scale: float = 1.0,
    post: dict | None = None,
    dynamic_cfg: dict | None = None,
    causal_cfg: dict | None = None,
    evt_cfg: dict | None = None,
    decided_until: int | None = None,
    use_value_floors: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unified factorial decision function applying any decision rule to any detector's scores.

    Returns ``(decision_scores, predictions, per_position_threshold)``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if rule == "static_raw":
        if threshold is None:
            raise ValueError("static_raw requires a validation-calibrated threshold")
        p = post or {}
        pred = apply_threshold(scores, threshold, p.get("min_event_length", 1), p.get("merge_gap", 0))
        return scores, pred, np.full(scores.shape, float(threshold), dtype=np.float64)
    if rule == "static_matched":
        if threshold is None:
            raise ValueError("static_matched requires a validation-calibrated threshold")
        pred, thr = static_matched_hysteresis(scores, float(threshold), confirm=5, cooldown=200)
        return scores, pred, thr
    if rule == "causal_adaptive":
        s = scores * float(unit_scale)
        pred, thr = causal_adaptive_hysteresis(s, raw_values, cfg=causal_cfg, use_value_floors=use_value_floors)
        return s, pred, thr
    if rule == "causal_evt":
        s = scores * float(unit_scale)
        vs = val_scores * float(unit_scale) if val_scores is not None else None
        pred, thr = causal_evt_dspot(vs, s, raw_values, cfg=evt_cfg, use_value_floors=use_value_floors)
        return s, pred, thr
    if rule == "telemanom_batch":
        s = scores * float(unit_scale)
        pred, eps = dynamic_threshold(s, raw_values, dynamic_cfg, decided_until=decided_until)
        return s, postprocess(pred, post), eps
    raise ValueError(f"Unknown decision rule {rule!r}; expected one of {DECISION_RULES}")
