# Technical Case Study: Disentangling Detectors, Thresholds, and Causality on NASA SMAP/MSL

## Executive Summary

In v1 of this project, a Telemanom-aligned LSTM with dynamic thresholding achieved **0.733 ± 0.022 event F1** vs **0.080 ± 0.018** for a static-threshold reference LSTM. A skeptical audit uncovered two confounds behind that 9× headline ratio:

1. **Unequal post-processing**: the static models ran with `merge_gap = 0, min_event_length = 1` (fragmenting detections into 1,764–2,881 false-alarm runs), while Telemanom dilated flags by `±100` samples and merged adjacent runs.
2. **Hidden smoothing & lookahead differences**: the v1 ablation (`lstm_dynamic`) changed EWMA `smoothing_span` from `30` to `105` and added `warmup_fill = 250` (which looks 500 samples ahead at startup), while Telemanom's batch windows introduce up to **69 samples** of decision delay and **39.7%–52.9% premature alarm starts**.

v2 fixes the evaluation protocol with a **9 × 5 Factorial Disentanglement Benchmark** (all 81 channels, 3 seeds for stochastic models, zero point-adjustment), adds **ESA-ADB operational metrics**, **TSB-AD VUS-PR**, **Affiliation F1**, and diagnostic **PA%K**, and builds a **strictly causal, fault-resilient streaming monitor**.

## Key Empirical Findings

### 1. Fragmentation Explains 79% of the v1 Static-vs-Dynamic Gap
Holding the exact same saved seed-42 reference LSTM weights, threshold, and smoothing span (`30`) fixed:
- `static_raw` (`merge_gap=0`): `Event F1 = 0.099`, `TP = 97`, `FP = 1,764`, `Point F1 = 0.387`
- `static_matched` (causal `confirm=5, cooldown=200`): **`Event F1 = 0.593`**, `TP = 96`, `FP = 124`, `Point F1 = 0.342`
- `telemanom_batch` (`span=30, wf=0`): `Event F1 = 0.718`, `TP = 79`, `FP = 37`, `Point F1 = 0.339`
- `telemanom_batch` (`span=105, wf=250`, exact v1 `lstm_dynamic`): `Event F1 = 0.704`, `TP = 63`, `FP = 12`, `Point F1 = 0.317`

Moving from `static_raw` to `static_matched` recovers **+0.494** of the **+0.626** gap (`0.099 → 0.725`, seed 42) — **79%** — before introducing dynamic thresholding or retraining.

### 2. A 0.63-Second Linear Model Matches or Beats 7.4 CPU-Hour LSTMs
On Apple M1 hardware across all 81 channels:
- **`ar_ridge`** (`lags=100, alpha=100.0`, telemetry only, deterministic single run): **0.63 s** training, **0.25 µs/sample** inference, **3.3 KB** artifact.
  - **#1 VUS-PR** under both `causal_adaptive` (**`0.479`**) and `telemanom_batch` (**`0.476`**; constant all-zero baseline = **`0.130`**).
  - **#1 strictly causal ESA Event $F_{0.5}$** under `causal_evt` (**`0.742`**, Alarming P **`0.966`**, ADTQC **`0.457`**, unadjusted **Point F1 = `0.467`**, `FP = 13`).
- **`telemanom`** (2×80 LSTM, 10-step horizon, 3 seeds): **26,568 s** (~7.4 single-thread CPU-hours), **503.3 µs/sample** inference, **344.6 KB** artifact.
  - `causal_adaptive`: `VUS-PR = 0.467 ± 0.007`, `Event F0.5 = 0.728 ± 0.026` (**42,171× slower training** than `ar_ridge`).
- **`sub_pca`** (causal sliding-window SVD, `W=50, k=5`, deterministic): **0.65 s** training, **0.33 µs/sample** inference, **3.2 KB** artifact.
  - **#1 `telemanom_batch` ESA Event $F_{0.5}$**: **`0.810`** (`FP = 6`, `TP = 59/104`).
- **`tcn`** (lightweight Causal Dilated 1D-CNN, 3 seeds on MPS): **386.7 s** (~6.4 min/seed), **132.1 µs/sample**, **28.9 KB**.
  - Matches 1-hour LSTM (`Event F1 0.720 vs 0.716` batch, `0.661 vs 0.664` causal, higher Point F1 `0.342 vs 0.322` batch and `0.271 vs 0.264` causal) at **9.5× faster training** and **7.9× smaller weights**.

### 3. The Hidden Operational Cost of Non-Causal Batch Thresholding
Using ESA-ADB's asymmetric timing quality curve (**ADTQC**) and **Premature Alarm Rate**:
- `telemanom_batch` dilates alarms backwards by `±100` samples and waits up to 69 samples per batch:
  - **39.9%–52.0%** of detected events among the top-6 detectors show a premature start time before true onset (`isolation_forest`: `20.0%`).
  - Median decision latency is **94–121 samples** (3-seed means; `84` is seed-42 `telemanom` only; `baseline`: `129`); mean `ADTQC (decision)` drops to **`0.242–0.349`**.
- Strictly causal `causal_adaptive` (zero lookahead, immediate release):
  - **6.7%–13.3%** premature alarms across the top-6 detectors (`lstm`: `6.7%`, `telemanom`: `7.3%`, `tcn`: `9.2%`, `arx_ridge`: `11.7%`, `sub_pca`: `11.8%`, `ar_ridge`: `13.3%`).
  - Median decision latency **46–50.5 samples** for top-5 (`sub_pca`: `61`); mean `ADTQC (decision)` rises to **`0.383–0.485`** with Alarming Precision **`0.944–0.984`**.

### 4. Negative Results & Honest Limitations
- **Command-channel ablation (`arx_ridge` vs `ar_ridge`)**: Adding raw one-hot command indicators at `t-1, t-2` did *not* monotonically help. Under `static_raw`, false-alarm runs nearly doubled (`537 → 998`). Under `causal_adaptive`, overall Event F1 dipped slightly (`0.663 → 0.656`). Under `telemanom_batch` on **MSL**, commands helped recall (`14 → 17` events, `0.538 → 0.607` Event F1), while slightly hurting SMAP (`0.754 → 0.733`). Takeaway: unregularized command flags inject novel test-mode variance on several channels.
- **Point Adjustment (`PA%0`) reverses rankings**: Under `static_raw`, the zero-training rolling z-score (`baseline`) scores **`PA%0 = 0.772`** (#1, beating LSTM `0.507` by +0.265) despite ranking #8/9 on unadjusted `PA%100` (`0.237`).
- **Fixed-margin POT/EVT (`causal_evt`) hurts TCN/LSTM precision slightly relative to `causal_adaptive`**: Predeclared `q=1e-4` (fitted once on validation residuals without online GPD refitting) excelled on well-behaved linear residuals (`ar_ridge` `F0.5=0.742, ptF1=0.467`; `arx_ridge` `ptF1=0.471`) and `isolation_forest` (`F0.5=0.716`), but produced more false alarms on TCN (`FP=54` vs `20`) and Sub-PCA (`FP=48` vs `20`), likely due to heavy-tailed non-stationary residuals violating the stationary GPD fit from short validation segments.
- **Independent adversarial review catch (`VUS-PR` bug fixed)**: An initial implementation used linear trapezoid integration from `(0, 1)` and normalized soft TP against unbuffered `sum(y_true)`, which inflated constant all-zero scores to `0.565`. Rewriting `range_pr_auc_score` to use step-wise Average Precision integration and `sum(y_buf)` normalization dropped constant all-zero scores to `0.130` (true prevalence) and matched `sklearn.metrics.average_precision_score` exactly at `buffer=0` (`0.4899 == 0.4899` on `ar_ridge`).
- **Benchmark-level scaling leak**: SMAP/MSL values were originally min-max scaled by the Telemanom authors using test-set statistics; no downstream method can undo that.
- **Uncalibratable channels**: 22 of 81 channels (19 with zero variance in training, 3 more with a flat validation segment); static calibration collapses near 0, so both 81-channel and 59-calibratable-channel subsets are always reported.
- **LCO edge selection**: Leave-channels-out validation for `causal_adaptive` often selects `k=7.0` or `9.0` (top of grid) when optimizing precision-heavy Event $F_{0.5}$, trading recall (`60 → 49` events for `arx_ridge`) for fewer false alarms (`19 → 9`).
