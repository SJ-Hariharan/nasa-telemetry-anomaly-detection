# Research Evidence & Design Decisions

Primary-source literature review informing the v2 upgrade of `nasa-telemetry-anomaly-detection`.

## Summary Matrix

| Work | Year / Venue | Source / Code | License | Key Finding Relevant to This Project | Decision |
|---|---|---|---|---|---|
| **Hundman et al. (Telemanom)** | 2018 / KDD | [arXiv:1802.04431](https://arxiv.org/abs/1802.04431), [khundman/telemanom](https://github.com/khundman/telemanom) | Apache-2.0 (code); Caltech BSD-style (data) | Introduced SMAP (54) / MSL (27) telemetry benchmark and nonparametric dynamic thresholding with error pruning (`p=0.13`, `buffer=100`, `30×70` batch windows). Caveat: dataset values min-max scaled by authors using test-set statistics. | Keep dataset & `telemanom_batch` comparator; explicitly expose its `±100` dilation and up-to-69-sample batch delay vs strictly causal engines. |
| **Siffer et al. (SPOT / DSPOT)** | 2017 / KDD | [HAL / KDD 2017](https://hal.science/hal-01640325) | Reference paper; implemented directly with SciPy `genpareto` | Extreme Value Theory (Peaks-Over-Threshold, GPD tail fit) yields principled streaming thresholds parametrized by target risk `q`. Drift-SPOT subtracts a causal moving baseline `M_t`. | Implement `causal_evt` (Drift-SPOT + hysteresis) initialized on validation residuals (zero test-label leakage). Test honestly against robust-IQR and Telemanom batch. |
| **Wu & Keogh** | 2021 / TKDE (arXiv 2020) | [arXiv:2009.13807](https://arxiv.org/abs/2009.13807) | Academic paper | Exposed 4 systemic flaws across widely cited TSAD benchmarks (including SMAP/MSL): triviality, mislabeled ground truth, unrealistic anomaly density, and run-to-failure bias ("illusion of progress"). | Never chase headline point-adjusted F1; add simple statistical/linear/subspace baselines (`robust_ewma`, `arx_ridge`, `sub_pca`) and report failures transparently. |
| **Kim et al. (PA%K)** | 2022 / AAAI | [arXiv:2109.05257](https://arxiv.org/abs/2109.05257) | Academic paper | Proved classical Point Adjustment (PA, flagging an entire ground-truth segment if ≥1 point matches) inflates random scores to near-perfect F1. Proposed PA%K requiring ≥K% coverage. | Do **not** optimize or headline PA-F1. Implement `PA%K` (`K ∈ {0, 10, 20, 50, 80, 100}`) strictly as a diagnostic inflation curve proving how misleading `PA%0` is relative to `PA%100`. |
| **Huet et al. (Affiliation Metrics)** | 2022 / KDD | [arXiv:2206.13167](https://arxiv.org/abs/2206.13167) | Academic paper | Parameter-free local evaluation measuring distance between predicted and true intervals normalized against a uniform random baseline inside each event's affiliation zone. | Implement `affiliation_metrics` (precision, recall, F1) in pure NumPy to evaluate localization without point-adjustment loopholes. |
| **Paparrizos et al. (VUS)** | 2022 / VLDB | [VUS (VLDB 2022)](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf), [thedatumorg/VUS](https://github.com/thedatumorg/VUS) | Apache-2.0 (ref) | Volume Under the Surface (`VUS-ROC`, `VUS-PR`) integrates range-adjusted PR/ROC curves over buffer tolerances `L ∈ [0, L_max]` using sloped trapezoid labels—threshold-free and lag-tolerant. | Implement `vus_pr` as the primary threshold-free ranking metric across all detectors. |
| **Liu & Paparrizos (TSB-AD)** | 2024 / NeurIPS D&B | [NeurIPS 2024](https://neurips.cc/virtual/2024/poster/97585), [TheDatumOrg/TSB-AD](https://github.com/TheDatumOrg/TSB-AD) | Apache-2.0 | Large-scale benchmark (1,070 series, 40 datasets, 40 algorithms). With VUS-PR and leak-free evaluation: **classical subspace/distance methods (`Sub-PCA`, `Sub-KNN`) and lightweight CNNs frequently beat Transformers (TranAD, Anomaly Transformer) and zero-shot Foundation Models (MOMENT, Chronos)**. | Adopt `Sub-PCA` (causal sliding-window SVD) and a lightweight **Causal Dilated TCN** (1D-CNN) rather than chasing heavy Transformer architectures. |
| **Kotowski et al. (ESA-ADB)** | 2024–2025 | [arXiv:2406.17826](https://arxiv.org/abs/2406.17826), [kplabs-pl/ESA-ADB](https://github.com/kplabs-pl/ESA-ADB) | MIT / Open benchmark | Co-designed with Spacecraft Operations Engineers (SOEs). Introduced operational metrics: **Corrected Event-wise $F_{0.5}$** (precision-weighted), **Alarming Precision** (penalizes fragmented duplicate alarms per event), and **ADTQC** (asymmetric timing quality curve penalizing premature *and* late triggers). | Implement operational ESA-ADB metric suite (`event_f05`, `alarming_precision`, `adtqc_decision`, `adtqc_localization`, `premature_alarm_rate`) to expose Telemanom's premature dilation and batch-release latency. |

## Modern Deep Architectures Considered & Rejected (with Evidence)

| Candidate | Why Not Adopted Here |
|---|---|
| **TranAD (VLDB 2022)** | Adversarial transformer; published SMAP/MSL scores rely heavily on point-adjustment and global test-label threshold tuning. Under TSB-AD unadjusted VUS-PR, underperforms simple CNN/LSTM/PCA baselines while adding unstable adversarial training overhead. |
| **Anomaly Transformer (ICLR 2022)** | Association-discrepancy attention criticized in subsequent reproducibility audits; high compute cost and weak unadjusted SMAP/MSL ranking performance. |
| **USAD (KDD 2020) / DCdetector (ICDE 2023)** | Adversarial/contrastive multivariate models add heavy compute and seed variance. Recent diagnostic studies note SMAP/MSL anomalies are predominantly per-channel (independent telemetry files with command indicators, not synchronized multi-sensor spacecraft buses). |
| **Time-Series Foundation Models (MOMENT / Chronos)** | Require hundreds of MB to GBs of weights and cloud GPUs; infeasible for local M1 8GB / 7GB free disk demo. Zero-shot FMs lag tuned classical/CNN baselines on TSB-AD-U subsequence anomalies. |
| **Why `ARX-Ridge` + `Sub-PCA` + `Causal Dilated TCN`?** | Each directly addresses a verified literature finding: `Sub-PCA` represents TSB-AD's top univariate subspace family; `ARX-Ridge` tests linear autoregressive/command predictability with exact linear feature attributions at ~4,000× lower training cost than LSTM; `Causal Dilated TCN` represents TSB-AD's lightweight CNN family with parallelizable MPS training and strictly causal receptive field. |

## Audit Findings Driving the v2 Direction

1. **Unequal post-processing confound in v1**: The v1 headline (`0.733` event F1 vs `0.080` static LSTM) compared Telemanom's `±100` buffered + pruned + `span=105` predictions against unsmoothed/raw `merge_gap=0, min_event_length=1` static predictions. Quick diagnostic on saved seed-42 scores showed:
   - Static LSTM (`merge_gap=0`): `evF1 = 0.099`, `FP = 1,764`
   - Static LSTM (`merge_gap=200, min_len=2`): `evF1 = 0.529`, `FP = 163` (same model, same threshold!)
   - Naive `|x_t - rolling_mean_100| + EWMA105 + dyn_thr`: `evF1 = 0.613`, `FP = 16`
   - `ARX-Ridge (lags=100, alpha=100)` in **3.3 seconds total**: `PR-AUC = 0.478`, `evF1 = 0.695`
   - `Sub-PCA (W=50, k=5)` in **2.9 seconds total**: `evF1 = 0.706`, `evP = 0.909`, `FP = 6`
2. **Smoothing confound in v1 ablation**: `configs/lstm_dynamic.yaml` changed `smoothing_span` from `30` to `105` and `warmup_fill` from `0` to `250`, despite `EXPERIMENTS.md` stating "only the decision rule changed." v2 explicitly ablates `span=30` vs `span=105` and `warmup_fill=0` vs `250`.
3. **Non-causality in Telemanom dynamic thresholding**: `dynamic_threshold.py` releases decisions per 70-sample batch (up to 69 future samples), dilates alarms backwards by `error_buffer=100` samples (causing premature start times prior to anomaly onset), and `smooth_errors(..., warmup_fill=250)` averages the first `500` errors into the first `250`.
4. **Missing CI, missing-data resilience, and incident investigation**: v1 had no `.github/workflows/ci.yml`, crashed inference on `NaN` values, and lacked grounded statistical explanations or exportable incident reports.

## Chosen Direction

**Factorial Disentanglement + Strictly-Causal Spacecraft Telemetry Anomaly Lab**:
1. Decouple **Detector** (8 families across statistical, linear, subspace, convolutional, and recurrent) from **Decision Engine** (`static_raw`, `static_matched`, `causal_evt`, `causal_adaptive`, `telemanom_batch`).
2. Evaluate every cell using **ESA-ADB operational metrics**, **TSB-AD VUS-PR**, **Affiliation F1**, and diagnostic **PA%K**, plus measured **compute/memory/latency**.
3. Ship a **strictly causal, fault-resilient streaming monitor** with data-quality flags, drift tracking, fault-injection stress tests, and statistically grounded incident attribution reports (Markdown/JSON)—running 100% locally on an M1 laptop with zero cloud dependency.
