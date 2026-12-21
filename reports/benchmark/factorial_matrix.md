# Factorial Benchmark: Detector Family × Decision Engine (NASA SMAP/MSL, 81 channels)

Every metric is unadjusted (NO point-adjustment in headlines; `PA%0` shown separately as a diagnostic only).
`causal_adaptive`, `causal_evt`, `static_raw`, and `static_matched` are **strictly causal** (zero future lookahead, immediate release).
`telemanom_batch` uses published Telemanom batch windows (`±100` dilation, up to 69-sample batch delay).

## Strictly Causal Leader (`causal_adaptive`, sorted by ESA Event F0.5)

| Detector | Seeds | Event F0.5 | Event F1 | TP/104 | FP | Alarming P | ADTQC (dec) | VUS-PR | Affil F1 | Point F1 | Med dec lat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lstm | 3 | 0.731 ± 0.010 | 0.664 ± 0.008 | 60 ± 1 | 17 ± 2 | 0.963 ± 0.008 | 0.485 ± 0.019 | 0.448 ± 0.002 | 0.625 ± 0.011 | 0.264 ± 0.006 | 48 |
| telemanom | 3 | 0.728 ± 0.026 | 0.680 ± 0.021 | 64 ± 2 | 20 ± 3 | 0.965 ± 0.008 | 0.432 ± 0.011 | 0.467 ± 0.007 | 0.660 ± 0.018 | 0.263 ± 0.011 | 49 |
| ar_ridge | 1 | 0.728 | 0.663 | 60 | 17 | 0.984 | 0.438 | 0.479 | 0.628 | 0.243 | 50 |
| arx_ridge | 1 | 0.714 | 0.656 | 60 | 19 | 0.984 | 0.454 | 0.467 | 0.630 | 0.247 | 46 |
| tcn | 3 | 0.713 ± 0.030 | 0.661 ± 0.018 | 61 ± 2 | 20 ± 5 | 0.949 ± 0.007 | 0.461 ± 0.007 | 0.434 ± 0.004 | 0.646 ± 0.015 | 0.271 ± 0.005 | 46 |
| sub_pca | 1 | 0.657 | 0.583 | 51 | 20 | 0.944 | 0.383 | 0.418 | 0.581 | 0.224 | 61 |
| isolation_forest | 3 | 0.636 ± 0.018 | 0.489 ± 0.017 | 37 ± 2 | 9 ± 1 | 1.000 ± 0.000 | 0.275 ± 0.035 | 0.302 ± 0.007 | 0.357 ± 0.017 | 0.224 ± 0.036 | 44 |
| baseline | 1 | 0.507 | 0.531 | 60 | 62 | 0.811 | 0.301 | 0.385 | 0.641 | 0.221 | 46 |
| robust_ewma | 1 | 0.450 | 0.508 | 67 | 93 | 0.770 | 0.396 | 0.418 | 0.696 | 0.237 | 44 |

## Non-Causal Batch Comparator (`telemanom_batch`, sorted by ESA Event F0.5)

| Detector | Seeds | Event F0.5 | Event F1 | TP/104 | FP | Premature % | ADTQC (dec) | VUS-PR | Point F1 | Med dec lat |
|---|---|---|---|---|---|---|---|---|---|---|
| sub_pca | 1 | 0.810 | 0.698 | 59 | 6 | 42.4% | 0.242 | 0.403 | 0.239 | 118 |
| lstm | 3 | 0.791 ± 0.034 | 0.716 ± 0.028 | 64 ± 2 | 11 ± 3 | 39.9% | 0.327 ± 0.012 | 0.452 ± 0.003 | 0.322 ± 0.009 | 121 |
| ar_ridge | 1 | 0.781 | 0.690 | 60 | 10 | 43.3% | 0.337 | 0.476 | 0.298 | 119 |
| telemanom | 3 | 0.774 ± 0.025 | 0.733 ± 0.022 | 70 ± 2 | 17 ± 3 | 51.4% | 0.331 ± 0.016 | 0.468 ± 0.008 | 0.335 ± 0.019 | 94 |
| tcn | 3 | 0.767 ± 0.046 | 0.720 ± 0.034 | 68 ± 2 | 17 ± 5 | 52.0% | 0.321 ± 0.017 | 0.445 ± 0.001 | 0.342 ± 0.014 | 118 |
| arx_ridge | 1 | 0.745 | 0.695 | 65 | 18 | 46.2% | 0.349 | 0.464 | 0.322 | 119 |
| baseline | 1 | 0.625 | 0.621 | 64 | 38 | 43.8% | 0.283 | 0.413 | 0.222 | 129 |
| robust_ewma | 1 | 0.561 | 0.612 | 75 | 66 | 44.0% | 0.248 | 0.425 | 0.248 | 120 |
| isolation_forest | 3 | 0.335 ± 0.005 | 0.173 ± 0.001 | 10 ± 0 | 1 ± 1 | 20.0% | 0.241 ± 0.003 | 0.306 ± 0.006 | 0.051 ± 0.001 | 121 |

## Ablation 1: Confound Decomposition (seed 42, same saved LSTM weights for rows 1–7)

| Step | Event F1 | Event F0.5 | TP/104 | FP | Point F1 | Premature % | ADTQC (dec) | Med dec lat |
|---|---|---|---|---|---|---|---|---|
| 1. Reference LSTM (span=30, static_raw) | 0.099 | 0.064 | 97 | 1764 | 0.387 | 22.7% | 0.498 | 16 |
| 2. + causal persistence (span=30, static_matched) | 0.593 | 0.488 | 96 | 124 | 0.342 | 41.7% | 0.314 | 14 |
| 3. + causal adaptive IQR (span=30, warmup_fill=0) | 0.677 | 0.721 | 64 | 21 | 0.254 | 4.7% | 0.452 | 45 |
| 4. + causal adaptive IQR (span=60, warmup_fill=0) | 0.670 | 0.743 | 60 | 15 | 0.258 | 6.7% | 0.463 | 46 |
| 5. Reference LSTM + Telemanom batch (span=30, wf=0) | 0.718 | 0.695 | 79 | 37 | 0.339 | 44.3% | 0.296 | 99 |
| 6. + smoothing span=105 (wf=0, telemanom_batch) | 0.693 | 0.767 | 62 | 13 | 0.310 | 40.3% | 0.332 | 119 |
| 7. + warmup_fill=250 (exact v1 lstm_dynamic) | 0.704 | 0.780 | 63 | 12 | 0.317 | 39.7% | 0.327 | 119 |
| 8. Telemanom-aligned LSTM (span=105, wf=250, batch) | 0.725 | 0.761 | 70 | 19 | 0.343 | 52.9% | 0.339 | 84 |

## Efficiency Profile (Apple M1, measured locally)

| Detector | Train time (81 ch, s) | Infer (µs/sample) | Peak alloc (MB) | Model size P-1 (KB) |
|---|---|---|---|---|
| baseline | 0.06 | 0.21 | 0.472 | 0.3 |
| robust_ewma | 0.69 | 1.70 | 13.228 | 0.3 |
| isolation_forest | 21.10 | 8.80 | 2.849 | 2494.0 |
| sub_pca | 0.65 | 0.33 | 13.100 | 3.2 |
| ar_ridge | 0.63 | 0.25 | 6.672 | 3.3 |
| arx_ridge | 0.92 | 0.69 | 19.178 | 4.4 |
| tcn | 386.66 | 132.14 | 11.950 | 28.9 |
| lstm | 3674.86 | 183.22 | 19.697 | 227.3 |
| telemanom | 26568.00 | 503.32 | 48.992 | 344.6 |

## Leave-Channels-Out Validation (`causal_adaptive` k multiplier, objective = Event F0.5)

| Detector | Default k=5.0 F0.5 | LCO-selected F0.5 | Default F1 | LCO F1 | Chosen k per fold |
|---|---|---|---|---|---|
| arx_ridge | 0.714 | 0.729 | 0.656 | 0.605 | [9.0, 9.0, 7.0, 9.0, 9.0] |
| sub_pca | 0.657 | 0.704 | 0.583 | 0.594 | [9.0, 9.0, 9.0, 9.0, 9.0] |
| tcn | 0.745 | 0.776 | 0.681 | 0.655 | [7.0, 7.0, 7.0, 7.0, 7.0] |
| lstm | 0.743 | 0.720 | 0.670 | 0.624 | [9.0, 5.0, 5.0, 9.0, 9.0] |
