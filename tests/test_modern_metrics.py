"""Unit tests for modern TSAD evaluation metrics (VUS-PR, PA%K, Affiliation, ESA-ADB)."""
import numpy as np
import pytest

from src.evaluation.metrics import point_counts, point_metrics
from src.evaluation.modern_metrics import (
    affiliation_metrics,
    esa_adb_metrics,
    pa_k_f1,
    range_pr_auc_score,
    vus_pr,
)


def test_vus_pr_perfect_vs_random_and_warmup():
    rng = np.random.default_rng(0)
    y = np.zeros(500, dtype=np.int8)
    y[200:240] = 1
    y[400:420] = 1
    perfect = np.zeros(500, dtype=np.float64)
    perfect[y == 1] = 10.0
    perfect[y == 0] = rng.uniform(0.0, 0.1, size=(y == 0).sum())
    noisy = rng.uniform(0.0, 1.0, size=500)

    v_perf = vus_pr(y, perfect, max_buffer_size=40, n_steps=5)
    v_rand = vus_pr(y, noisy, max_buffer_size=40, n_steps=5)
    # With honest sum(y_buf) denominator, exact GT match scores ~0.75-1.0 (unflagged slopes lower recall)
    assert v_perf > 0.70
    assert v_rand < 0.30
    assert v_perf > v_rand + 0.45

    # Warm-up NaNs are excluded cleanly
    perf_nan = perfect.copy()
    perf_nan[:50] = np.nan
    assert vus_pr(y, perf_nan, max_buffer_size=40, n_steps=5) == pytest.approx(v_perf, abs=0.05)

    # Test regression checks from adversarial audit C1:
    # 1. Constant all-zero scores must score ~prevalence, NEVER ~0.56!
    const_s = np.zeros(500, dtype=np.float64)
    v_const = vus_pr(y, const_s, max_buffer_size=40, n_steps=5)
    assert v_const < 0.25
    assert v_const < v_perf - 0.5

    # 2. Buffer-only scores (miss GT completely) must NOT get inflated score
    buf_only = np.zeros(500, dtype=np.float64)
    buf_only[185:200] = 5.0
    buf_only[240:255] = 5.0
    assert vus_pr(y, buf_only, max_buffer_size=40, n_steps=5) < 0.25

    # 3. Buffer=0 matches sklearn Average Precision closely
    from sklearn.metrics import average_precision_score
    ap_sk = average_precision_score(y, noisy)
    assert range_pr_auc_score(y, noisy, buffer_size=0, n_thresholds=None) == pytest.approx(ap_sk, abs=1e-6)

    # Single-class returns None
    assert vus_pr(np.zeros(100, dtype=np.int8), np.arange(100, dtype=np.float64)) is None
    # Zero buffer works cleanly
    assert range_pr_auc_score(y, perfect, buffer_size=0) == pytest.approx(1.0, abs=0.02)


def test_pa_k_monotonic_and_pa100_matches_point_f1():
    y = np.zeros(200, dtype=np.int8)
    seqs = [[50, 99], [150, 159]]  # lengths 50 and 10
    y[50:100] = 1
    y[150:160] = 1
    pred = np.zeros(200, dtype=np.int8)
    pred[55:60] = 1   # 5/50 = 10% of event 1
    pred[150:156] = 1 # 6/10 = 60% of event 2
    pred[10:15] = 1   # 5 FP points

    res = pa_k_f1(y, pred, seqs, ks=(0, 10, 20, 50, 80, 100))
    pt = point_metrics(point_counts(y, pred))
    assert res["pa_100_f1"] == pytest.approx(pt["f1"])
    # Monotonic non-increasing with K
    f1s = [res[f"pa_{k}_f1"] for k in (0, 10, 20, 50, 80, 100)]
    assert all(a >= b - 1e-12 for a, b in zip(f1s, f1s[1:]))
    # PA%0 inflates drastically compared to unadjusted PA%100
    assert res["pa_0_f1"] > res["pa_100_f1"] + 0.5


def test_affiliation_exact_match_and_degradation():
    seqs = [[100, 120], [300, 320]]
    n = 450
    exact = np.zeros(n, dtype=np.int8)
    exact[100:121] = 1
    exact[300:321] = 1
    m_exact = affiliation_metrics(seqs, exact, n)
    assert m_exact["affiliation_precision"] == pytest.approx(1.0)
    assert m_exact["affiliation_recall"] == pytest.approx(1.0)
    assert m_exact["affiliation_f1"] == pytest.approx(1.0)

    shifted = np.zeros(n, dtype=np.int8)
    shifted[140:161] = 1
    shifted[340:361] = 1
    m_shift = affiliation_metrics(seqs, shifted, n)
    assert 0.0 < m_shift["affiliation_f1"] < m_exact["affiliation_f1"]

    empty = affiliation_metrics(seqs, np.zeros(n, dtype=np.int8), n)
    assert empty["affiliation_f1"] == 0.0

    assert affiliation_metrics([], exact, n)["affiliation_f1"] is None


def test_esa_adb_alarming_precision_and_adtqc():
    seqs = [[100, 150]]  # length 51
    # Fragmented: 2 distinct predicted runs hit 1 event -> alarming_precision = 0.5
    frag = np.zeros(300, dtype=np.int8)
    frag[102:110] = 1
    frag[130:140] = 1
    m_frag = esa_adb_metrics(seqs, frag)
    assert m_frag["alarming_precision"] == pytest.approx(0.5)
    assert m_frag["event_f05"] == pytest.approx(1.0)
    assert m_frag["premature_alarm_rate"] == pytest.approx(0.0)
    assert m_frag["adtqc_localization"] > 0.9

    # Premature backward-dilated start (starts 40 samples BEFORE onset)
    early = np.zeros(300, dtype=np.int8)
    early[60:150] = 1
    m_early = esa_adb_metrics(seqs, early)
    assert m_early["premature_alarm_rate"] == pytest.approx(1.0)
    assert m_early["adtqc_localization"] < 0.05

    # Batch-release delay arriving AFTER event ended -> adtqc_decision == 0.0
    late_rel = np.arange(300)
    late_rel[100:151] = 200  # alert released at 200 > event end 150
    clean = np.zeros(300, dtype=np.int8)
    clean[100:120] = 1
    m_late = esa_adb_metrics(seqs, clean, release=late_rel)
    assert m_late["adtqc_localization"] == pytest.approx(1.0)
    assert m_late["adtqc_decision"] == pytest.approx(0.0)
