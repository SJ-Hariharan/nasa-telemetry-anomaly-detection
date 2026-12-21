# Experiments

All results below were measured by this repository's code on the real NASA SMAP/MSL Telemanom benchmark (81 labelled channels, 104 labelled anomaly sequences after merging P-2's overlapping rows). Raw outputs live in `reports/runs/<run>/` and `reports/benchmark/`.

---

## v2 Factorial Benchmark (`reports/benchmark/factorial_matrix.md`)

Decouples **9 detector families** from **5 decision engines** (`static_raw`, `static_matched`, `causal_evt`, `causal_adaptive`, `telemanom_batch`). All hyperparameters were predeclared prior to test evaluation:
- `robust_ewma`: trailing median/MAD (`W=100, min_mad=0.01`)
- `sub_pca`: causal sliding-window SVD (`W=50, k=5`)
- `ar_ridge` / `arx_ridge`: closed-form Ridge (`lags=100, alpha=100.0, raw_units=True`)
- `tcn`: Causal Dilated 1D-CNN (`W=60, ch=24, k=3, dilations=[1,2,4], dropout=0.2, lr=1e-3, epochs=20, patience=6, raw_units=True`, 3 seeds on Apple M1 MPS)
- `static_matched`: validation `Q_0.995` + causal persistence (`confirm=5, cooldown=200`)
- `causal_adaptive`: trailing median/IQR (`W=1500, warmup=200, k=5.0, min_rel=0.05, min_err=0.05, confirm=15, cooldown=100, release=0.7`)
- `causal_evt`: fixed-margin drift-baseline POT/EVT fitted once on validation residuals (`q=1e-4, level=0.95, W=500, confirm=10, cooldown=100`; no online GPD refitting)
- `telemanom_batch`: published constants (`p=0.13, 30×70, buffer=100, l_s=250`)

### Key v2 Tables

See [`reports/benchmark/factorial_matrix.md`](reports/benchmark/factorial_matrix.md) for the full auto-generated tables covering:
- Strictly causal `causal_adaptive` leaderboard (sorted by ESA Event $F_{0.5}$)
- Non-causal `telemanom_batch` comparator leaderboard
- **Ablation 1**: Confound decomposition (Rows 1–7 use identical seed-42 saved reference LSTM weights; Row 1 reproduces v1 exactly at `Event F1 = 0.099, TP = 97, FP = 1,764, Point F1 = 0.387`; Row 2 jumps to **`0.593`** with matched causal persistence alone)
- **Efficiency Profile**: Apple M1 training time (81 ch), inference latency (µs/sample), peak Python allocation (MB), serialized model size on `P-1` (KB)
- **Leave-Channels-Out Validation** for `causal_adaptive` `k ∈ {3, 4, 5, 6, 7, 9}` optimizing ESA $F_{0.5}$

### Highlights from `factorial_matrix.csv`, `ablations.json`, and `resilience.json`
- **Best strictly causal ESA $F_{0.5}$**: `ar_ridge + causal_evt` = **`0.742`** (`Event F1 = 0.655`, `TP = 57/104`, `FP = 13`, unadjusted `Point F1 = 0.467`, `Med dec lat = 47`).
- **Best unadjusted Point F1 overall**: `arx_ridge + causal_evt` = **`0.471`** (`Event F1 = 0.667`, `TP = 65/104`, `FP = 26`, `Med dec lat = 48`).
- **Best threshold-free VUS-PR**: `ar_ridge` (deterministic, 1 run) = **`0.479`** (`causal_adaptive` EWMA-60) / **`0.476`** (`telemanom_batch` EWMA-105), outperforming `telemanom` (`0.467 ± 0.007`/`0.468 ± 0.008`, 3 seeds) and `lstm` (`0.448 ± 0.002`/`0.452 ± 0.003`, 3 seeds). Sanity check: constant all-zero scores = **`0.130`** (true prevalence); `range_pr_auc(buffer=0)` matches `sklearn.metrics.average_precision_score` (`0.4899 == 0.4899`).
- **Best `telemanom_batch` ESA $F_{0.5}$**: `sub_pca` = **`0.810`** (`FP = 6`, `TP = 59/104`).
- **PA%K Inflation Proof (`reports/benchmark/pa_k_curve.csv`)**: Under `static_raw`, rolling z-score (`baseline`) scores `PA%0 = 0.772` (#1) vs `PA%100 = 0.237` (#8/9). Under `telemanom_batch`, `arx_ridge` scores `PA%0 = 0.849` vs `PA%100 = 0.322`.
- **Command-channel ablation (`arx_ridge` vs `ar_ridge`)**: Under `static_raw`, raw commands nearly doubled false alarms (`537 → 998`). Under `causal_adaptive`, overall Event F1 dipped (`0.663 → 0.656`). Under `telemanom_batch`, commands helped MSL (`0.538 → 0.607` Event F1, `14 → 17` TP) while hurting SMAP (`0.754 → 0.733`).
- **Fault-injection resilience (`reports/benchmark/resilience.json`)**: Across 8 representative channels × 6 synthetic perturbations (`dropout_10`, `dropout_50`, `noise_0.5`, `noise_2.0`, `step_drift_0.8`, `flatline_150`): **0 crashes**, `100%` quality-flag rate on dropouts/flatlines/`noise_2.0`, and `avg_suppressed_stale = 7.0` on `dropout_50`.

---

## Preserved v1 Reference Runs (`reports/benchmark/benchmark.md`)

All v1 reference artifacts remain untouched for exact historical traceability:

| Run | Config | What | Status |
|---|---|---|---|
| `full`, `full_seed1`, `full_seed2` | `default.yaml`, `seed1/2.yaml` | z-score, Isolation Forest, reference LSTM (static thresholds) | preserved |
| `lstm_dynamic`, `_seed1`, `_seed2` | `lstm_dynamic*.yaml` | saved reference LSTM + Telemanom dynamic (`span=105, wf=250`) | preserved |
| `telemanom`, `_seed1`, `_seed2` | `telemanom*.yaml` | Telemanom-aligned LSTM (`l_s=250, 2×80, 10-step`) + dynamic | preserved |
| `classical_v2` | `classical_v2.yaml` | `robust_ewma`, `sub_pca`, `ar_ridge`, `arx_ridge` (3.9 s CPU) | new (v2) |
| `tcn_v2`, `_seed1`, `_seed2` | `tcn_v2*.yaml` | Causal Dilated TCN (`W=60, ch=24`, 3 seeds MPS) | new (v2) |

| Method (v1 headline) | Event F1 | Events found (of 104) | False-alarm events | Event precision | Point F1 | Point recall | Median decision latency |
|---|---|---|---|---|---|---|---|
| `telemanom` | 0.733 ± 0.022 | 70 ± 2 | 17 ± 3 | 0.805 ± 0.028 | 0.335 ± 0.019 | 0.234 ± 0.014 | 94 |
| `lstm_dynamic` | 0.716 ± 0.028 | 64 ± 2 | 11 ± 3 | 0.851 ± 0.039 | 0.322 ± 0.009 | 0.220 ± 0.007 | 121 |
| `lstm` (static raw) | 0.080 ± 0.018 | 97 ± 1 | 2314 ± 567 | 0.042 ± 0.010 | 0.390 ± 0.009 | 0.699 ± 0.009 | 19 |
| `isolation_forest` | 0.062 ± 0.003 | 72 ± 1 | 2133 ± 94 | 0.033 ± 0.002 | 0.302 ± 0.021 | 0.325 ± 0.025 | 27 |
| `baseline` | 0.056 ± 0.000 | 86 ± 0 | 2881 ± 0 | 0.029 ± 0.000 | 0.237 ± 0.000 | 0.195 ± 0.000 | 37 |

## Not Done / Not Verified
- Upstream test-set scaling leak: the original Telemanom authors min-max scaled channels using test-set statistics (shared by every method and unremovable downstream).
- Exact Keras/TF1 Telemanom reproduction (differences in `docs/methodology.md` §8).
- Cloud GPU / Colab / Kaggle execution (all v2 workloads ran locally on Apple M1 CPU/MPS).
- Transformer / Foundation-model training (excluded based on TSB-AD NeurIPS 2024 evidence and local compute/disk constraints; documented in `docs/research_evidence.md`).
