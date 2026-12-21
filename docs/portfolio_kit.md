# Portfolio & Interview Kit — Spacecraft Telemetry Anomaly Lab v2

Every number below is copied directly from verified artifacts under `reports/benchmark/`.

## Short Portfolio Description
Audited and upgraded a spacecraft telemetry anomaly detection benchmark on all 81 NASA SMAP/MSL channels into a **9 × 5 factorial study (detector family × decision engine)** with **strictly causal online streaming**, **ESA-ADB operational metrics** ($F_{0.5}$, Alarming Precision, ADTQC), **TSB-AD VUS-PR**, and **fault-injection resilience**. Exposed that 79% of a prior `0.099 → 0.725` event-F1 jump stemmed from unequal post-processing, and demonstrated that a 0.63 s linear `AR-Ridge` model achieves the highest threshold-free VUS-PR (`0.479`) and strictly causal ESA $F_{0.5}$ (`0.742`, unadjusted Point F1 `0.467`) while cutting training time by >42,000× relative to a 7.4 CPU-hour Telemanom LSTM.

## Three Evidence-Backed Resume Bullets
1. **Deconfounded a spacecraft telemetry benchmark across all 81 NASA SMAP/MSL channels (9 detectors × 5 decision engines, zero point-adjustment):** proved that 79% of an earlier `0.099 → 0.725` event-F1 gap came from run-fragmentation (`merge_gap=0` vs `±100` dilation), lifting static LSTM event F1 from `0.099` to `0.593` using the exact same weights and threshold.
2. **Engineered strictly causal online anomaly detection (Robust-IQR hysteresis & fixed-margin drift-baseline POT/EVT) plus fast classical/convolutional baselines:** a 0.63 s `AR-Ridge` model (3.3 KB, 0.25 µs/sample) outperformed 7.4 CPU-hour LSTMs on TSB-AD VUS-PR (`0.479` vs `0.467`) and led strictly causal ESA-ADB $F_{0.5}$ (`0.742`, Point F1 `0.467`), while cutting premature alarms from `39.9%–52.0%` to `6.7%–13.3%` across the top-6 detectors and halving median decision latency (`46–50.5` vs `94–121` samples for top-5).
3. **Built a reproducible, fault-resilient Telemetry Anomaly Lab (Python, PyTorch MPS, Streamlit, GitHub Actions CI):** added zero-lookahead perturbation tests, NaN dropout imputation with stale-alert suppression (0 crashes across 48 controlled fault-injection trials), exact ARX linear attributions with exportable Markdown/JSON incident reports, and 131+ passing unit, causality, streaming, and headless dashboard tests.

## 60-Second Interview Explanation
"I started with a standard NASA SMAP/MSL anomaly detection project where an LSTM with Telemanom's dynamic threshold scored 0.733 event F1 against 0.080 for a static-threshold LSTM. Instead of stopping there, I audited it like a production ML system and found two methodological confounds: the static baseline didn't merge fragmented alert runs, and the dynamic ablation secretly changed error smoothing and added 70-sample batch delay plus 100-sample backward dilation.

So I rebuilt it as a 9 × 5 factorial benchmark comparing statistical, linear, subspace, dilated TCN, and LSTM detectors under identical strictly causal and batch decision engines, evaluated with modern literature metrics — VUS-PR, Affiliation F1, and ESA-ADB's $F_{0.5}$, Alarming Precision, and timing quality curve (ADTQC) — with zero point-adjustment.

Two surprising results stood out: first, simply adding matched causal persistence fixed 79% of the old gap (0.099 to 0.593 on the exact same LSTM weights). Second, a 0.63-second closed-form AR-Ridge model beat the 7.4-hour Telemanom LSTM on threshold-free VUS-PR (0.479 vs 0.467; constant all-zero baseline = 0.130) and achieved the top strictly causal ESA $F_{0.5}$ (0.742, Point F1 0.467) at over 42,000× faster training. I wrapped everything into a strictly causal streaming monitor with fault injection, grounded incident report export, CI verification, and a 7-page interactive dashboard that runs completely locally on an M1 Mac."

## Ten Tough Senior-ML Interview Questions & Verified Answers
1. **Why didn't you implement TranAD, Anomaly Transformer, or a Time-Series Foundation Model?**
   - Literature audits (TSB-AD, NeurIPS 2024; Wu & Keogh 2021; Kim et al. 2022) show published SMAP/MSL Transformer gains rely heavily on point-adjustment (`PA%0`). On our data, `PA%0` gives a naive rolling z-score `0.772` F1 while its unadjusted `PA%100` is `0.237`. Testing TSB-AD's recommended subspace (`Sub-PCA`) and lightweight CNN (`Causal Dilated TCN`) families alongside linear `AR-Ridge` directly tested whether deep capacity beats strong simple baselines under unadjusted VUS-PR. It didn't.
2. **Wait — why did `ar_ridge` beat `arx_ridge` under static/causal rules?**
   - Adding raw one-hot command indicators at `t-1, t-2` nearly doubled `static_raw` false alarms (`537 → 998`) because novel test-time command modes perturb the linear forecast. On MSL under `telemanom_batch`, commands *did* boost recall (`14 → 17` events, `0.538 → 0.607` F1), showing the signal is mission-dependent rather than universally helpful.
3. **Is your `causal_adaptive` engine truly zero-lookahead?**
   - Yes, verified by automated perturbation tests (`tests/test_causality_and_detectors.py`): changing `array[t+1:]` to `100.0` leaves scores and binary predictions at `0..t` bit-identical for all v2 detectors and causal decision engines. In contrast, our test explicitly demonstrates `telemanom_batch` flips predictions *before* a future burst due to `±100` backward dilation and shared 2,100-sample batch windows.
4. **Did you tune `k=5.0` or `q=1e-4` on test labels?**
   - No. All hyperparameters were predeclared before test evaluation. We separately ran 5-fold stratified Leave-Channels-Out CV for `k ∈ {3, 4, 5, 6, 7, 9}` optimizing ESA $F_{0.5}$; held-out folds stayed close to default (`tcn`: `0.745 → 0.776`, `arx_ridge`: `0.714 → 0.729`, `lstm`: `0.743 → 0.720`).
5. **Why is `event_f1` lenient, and how did you counteract it?**
   - Any-overlap event matching counts a 1-sample touch inside a 4,000-sample anomaly as a full hit, and long padded segments game it. We counteract it by reporting unadjusted point F1 (`PA%100`), threshold-free `VUS-PR`, parameter-free `Affiliation F1`, and ESA-ADB's `Alarming Precision` + asymmetric `ADTQC`.
6. **How did you catch and fix your own bug during the upgrade?**
   - Inspecting Row 1 of Ablation 1 showed `0.169` instead of the known `0.099` reference LSTM seed-42 result. Tracing the discrepancy revealed `lstm` was the sole forecaster fitted with z-scored `ValueScaler` (`raw_units=False`), so recovering benchmark-unit residuals required multiplying `stored_thr` by `scaler.std`. Fixing it reproduced `0.099`, `TP=97`, `FP=1,764`, and `Point F1=0.387` exactly.
7. **Why did `causal_evt` beat `causal_adaptive` on `ar_ridge` but lose on `tcn`?**
   - `causal_evt` fits a stationary GPD tail to short validation residuals (62–862 samples). That works cleanly on regularized linear residuals (`ar_ridge` `F0.5=0.742, ptF1=0.467`), but neural models exhibit larger validation-to-test non-stationarity, inflating `tcn` false alarms (`FP=54` vs `20`).
8. **Can this still leak information despite all your checks?**
   - Yes, at the *dataset* level: the original Telemanom authors min-max scaled channels using test-set statistics. Every published SMAP/MSL paper shares that leak, and we explicitly disclose it rather than claiming deployment-grade validity.
9. **What happens with 19 constant-training channels?**
   - `ValueScaler` keeps `std=1.0`, `SubPCADetector` stores an empty orthogonal basis without divide-by-zero warnings, `ARXRidgeDetector` predicts constant mean, and every static threshold is flagged `calibratable: false`. We report both all 81 channels and the fixed 59-channel calibratable subset.
10. **How does the incident attribution avoid hallucinating root causes?**
    - Zero LLMs. Every report contains strictly deterministic evidence: pre-incident median/IQR vs peak excursion, forecast residual peak, exact additive linear weights `w_j · Δx_j` for `ARX-Ridge`, and concurrent command toggles near onset—with an explicit disclaimer distinguishing statistical departure from verified physical root cause.

## 3-Minute Live Demo Script
1. **Overview (30 s):** Highlight the v1 headline vs the **v2 Pareto frontier** (toggle `VUS-PR` → `Event F0.5`, pointing at `AR-Ridge` at 0.63 s vs `Telemanom` at 26,568 s) and the **Confound decomposition table** (`0.099 → 0.593`).
2. **Compare methods (45 s):** Walk through the **Detector × Decision Engine heatmap**, switch to **Efficiency & PA%K**, show how `PA%0` makes rolling z-score look #1 (`0.772`) while `PA%100` reveals the truth (`0.237`), then glance at the **Command ablation** and **Resilience** tables.
3. **Channel timeline & Attribution (45 s):** Pick a showcase channel, toggle **Forecast overlay**, **Command strip**, and **Causal adaptive**, open **Incident investigation & attribution**, and show the downloadable Markdown/JSON report.
4. **Historical replay + Fault Injection (60 s):** Emphasize the `HISTORICAL REPLAY — NOT LIVE TELEMETRY` banner, step forward with **Overlay causal adaptive** enabled to show zero-lag arrival vs batch delay, then inject **Dropout (40 NaN steps)** to demonstrate live data-quality flagging and stale-alert suppression.
