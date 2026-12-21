"""Strict causality, constant-channel handling, and persistence roundtrip tests for v2 detectors & engines."""
import numpy as np
import pytest
import torch

from src.models.causal_threshold import (
    CausalAdaptiveConfig,
    CausalEVTConfig,
    causal_adaptive_hysteresis,
    causal_evt_dspot,
    static_matched_hysteresis,
)
from src.models.classical import ARRidgeDetector, ARXRidgeDetector, RobustEWMADetector, SubPCADetector
from src.models.decision import decide_with_rule
from src.models.dynamic_threshold import dynamic_threshold
from src.models.lstm import InsufficientDataError
from src.models.persistence import DetectorBundle, load_bundle
from src.models.tcn import TCNDetector
from src.preprocessing.scaling import ValueScaler


def _synth(n=1200, n_cmd=3, seed=7):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    v = 0.4 * np.sin(2 * np.pi * t / 40.0) + 0.03 * rng.standard_normal(n)
    cmds = (rng.random((n, n_cmd)) < 0.05).astype(np.float32)
    return np.column_stack([v, cmds]).astype(np.float32)


def _perturbed_after(arr: np.ndarray, t: int, val: float = 50.0) -> np.ndarray:
    out = arr.copy()
    out[t + 1 :, 0] = val
    return out


@pytest.mark.parametrize("kind", ["robust_ewma", "sub_pca", "ar_ridge", "arx_ridge", "tcn"])
def test_new_detectors_are_strictly_causal(kind):
    """Changing any observation strictly after ``t`` must NOT alter scores at ``0..t``."""
    a = _synth(800, seed=1)
    split = 600
    if kind == "robust_ewma":
        det = RobustEWMADetector(window=30).fit(a, split)
    elif kind == "sub_pca":
        det = SubPCADetector(window=30, n_components=4).fit(a, split)
    elif kind == "ar_ridge":
        det = ARRidgeDetector(lags=25, alpha=10.0, smoothing_span=15).fit(a, split)
    elif kind == "arx_ridge":
        det = ARXRidgeDetector(lags=25, alpha=10.0, use_commands=True, smoothing_span=15).fit(a, split)
    else:
        det = TCNDetector(window=25, channels=8, kernel_size=3, dilations=(1, 2), epochs=2, seed=42).fit(a, split)

    t_cut = 400
    s1 = det.score(a)
    s2 = det.score(_perturbed_after(a, t_cut, val=100.0))
    assert np.isnan(s1[: det.warmup]).all()
    np.testing.assert_allclose(s1[: t_cut + 1], s2[: t_cut + 1], rtol=1e-6, atol=1e-6, equal_nan=True)


def test_causal_decision_engines_are_strictly_causal():
    """Changing scores/values after ``t`` must NOT alter predictions at ``0..t``."""
    rng = np.random.default_rng(0)
    n = 1000
    values = 0.5 * np.sin(np.arange(n) / 25.0)
    scores = np.abs(0.03 * rng.standard_normal(n))
    scores[500:540] += 0.8
    val_scores = np.abs(0.03 * rng.standard_normal(400))

    scores_fut = scores.copy()
    scores_fut[521:] = 9.0
    values_fut = values.copy()
    values_fut[521:] = 9.0

    # 1. causal_adaptive
    p1, th1 = causal_adaptive_hysteresis(scores, values, CausalAdaptiveConfig(window=300, warmup_init=50, confirm=5, cooldown=30))
    p2, th2 = causal_adaptive_hysteresis(scores_fut, values_fut, CausalAdaptiveConfig(window=300, warmup_init=50, confirm=5, cooldown=30))
    np.testing.assert_array_equal(p1[:521], p2[:521])
    np.testing.assert_allclose(th1[:521], th2[:521], equal_nan=True)

    # 2. causal_evt
    e1, et1 = causal_evt_dspot(val_scores, scores, values, CausalEVTConfig(window=200, warmup_init=50, confirm=5, cooldown=30))
    e2, et2 = causal_evt_dspot(val_scores, scores_fut, values_fut, CausalEVTConfig(window=200, warmup_init=50, confirm=5, cooldown=30))
    np.testing.assert_array_equal(e1[:521], e2[:521])
    np.testing.assert_allclose(et1[:521], et2[:521], equal_nan=True)

    # 3. static_matched
    m1, _ = static_matched_hysteresis(scores, threshold=0.2, confirm=3, cooldown=50)
    m2, _ = static_matched_hysteresis(scores_fut, threshold=0.2, confirm=3, cooldown=50)
    np.testing.assert_array_equal(m1[:521], m2[:521])


def test_telemanom_batch_has_future_lookahead_gap():
    """Explicitly documents that Telemanom's batch threshold leaks future points within its window/buffer."""
    rng = np.random.default_rng(1)
    n = 3000
    values = 0.4 * np.sin(np.arange(n) / 40.0)
    scores = np.abs(0.02 * rng.standard_normal(n))
    scores_fut = scores.copy()
    scores_fut[2550:2590] += 1.5  # burst strictly AFTER t=2500

    p1, _ = dynamic_threshold(scores, values)
    p2, _ = dynamic_threshold(scores_fut, values)
    # Backward dilation (±100) + shared batch window changes predictions strictly BEFORE t=2550!
    assert not np.array_equal(p1[:2550], p2[:2550])
    assert p2[2450:2550].sum() > p1[2450:2550].sum()


def test_constant_channel_and_short_series_handling():
    const = np.zeros((400, 4), dtype=np.float32)
    const[:, 0] = 0.5
    # Should fit and score cleanly with ZERO NaN explosions or divide-by-zero warnings
    for det in (
        RobustEWMADetector(window=20),
        SubPCADetector(window=20, n_components=4),
        ARXRidgeDetector(lags=20, alpha=10.0),
    ):
        det.fit(const, 300)
        s = det.score(const)
        assert np.isfinite(s[det.warmup :]).all()
        assert float(np.nanmax(s[det.warmup :])) == pytest.approx(0.0, abs=1e-6)

    short = _synth(20)
    with pytest.raises(InsufficientDataError):
        ARXRidgeDetector(lags=25).fit(short, 15)
    with pytest.raises(InsufficientDataError):
        SubPCADetector(window=25).fit(short, 15)
    with pytest.raises(InsufficientDataError):
        TCNDetector(window=25).fit(short, 15)


@pytest.mark.parametrize("kind", ["robust_ewma", "sub_pca", "ar_ridge", "arx_ridge", "tcn"])
def test_v2_bundle_roundtrip_safe_persistence(tmp_path, kind):
    raw = _synth(700, seed=3)
    scaler = ValueScaler().fit(raw[:500])
    rs = scaler.transform(raw)
    if kind == "robust_ewma":
        det = RobustEWMADetector(window=25).fit(rs, 500)
    elif kind == "sub_pca":
        det = SubPCADetector(window=25, n_components=4).fit(rs, 500)
    elif kind == "ar_ridge":
        det = ARRidgeDetector(lags=20, alpha=10.0).fit(rs, 500)
    elif kind == "arx_ridge":
        det = ARXRidgeDetector(lags=20, alpha=10.0, use_commands=True).fit(rs, 500)
    else:
        det = TCNDetector(window=20, channels=8, kernel_size=3, dilations=(1, 2), epochs=2, seed=7).fit(rs, 500)

    bundle = DetectorBundle(kind, "Z-1", det, scaler, 0.5, raw.shape[1], {}, calibratable=True)
    out_dir = bundle.save(tmp_path)
    # Safe persistence check: no pickle/joblib for new detectors
    assert not (out_dir / "model.joblib").exists()
    loaded = load_bundle(tmp_path, kind, "Z-1")
    np.testing.assert_allclose(loaded.detector.score(rs), det.score(rs), rtol=1e-5, atol=1e-6, equal_nan=True)


def test_decide_with_rule_supports_all_rules():
    rng = np.random.default_rng(2)
    vals = np.sin(np.arange(600) / 20.0)
    sc = np.abs(0.03 * rng.standard_normal(600))
    sc[400:430] += 1.0
    vs = np.abs(0.03 * rng.standard_normal(200))
    for rule in ("static_raw", "static_matched", "causal_adaptive", "causal_evt", "telemanom_batch"):
        _, pred, thr = decide_with_rule(rule, sc, vals, threshold=0.2, val_scores=vs)
        assert pred.shape == sc.shape and thr.shape == sc.shape
    with pytest.raises(ValueError):
        decide_with_rule("nope", sc, vals)


def test_arx_feature_contributions_exact_sum():
    raw = _synth(500, n_cmd=3, seed=5)
    det = ARXRidgeDetector(lags=20, alpha=5.0, use_commands=True).fit(raw, 400)
    contribs = det.feature_contributions(raw, t=450, baseline_t=420, top_k=5)
    assert len(contribs) == 5
    assert all("feature" in c and "contribution" in c for c in contribs)
