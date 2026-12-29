# NASA SMAP/MSL Telemetry Anomaly Detection Lab (v2)

A rigorous, reproducible **9 × 5 factorial benchmark** (detector family × decision engine) and **strictly causal streaming monitoring lab** for the public NASA SMAP/MSL (Telemanom, KDD 2018) spacecraft telemetry dataset — **81 labelled channels, 104 anomaly sequences** (after merging P-2's overlapping rows), **zero point-adjustment** in headline metrics, and **100% local execution** on Apple M1 without a cloud GPU.

> Historical, anonymised benchmark data — **not** a live NASA feed, **not** affiliated with NASA, and **not** a physical fault-diagnosis system. Statistical flags indicate departure from training behaviour, not verified root causes.

## Why v2 Matters: Three Verified Discoveries

1. **79% of v1's `0.099 → 0.725` event-F1 jump was run-fragmentation.** Holding the exact same saved seed-42 reference LSTM weights, threshold, and smoothing span (`30`) fixed, simply adding matched causal persistence (`confirm=5, cooldown=200`) lifts static LSTM event F1 from **`0.099`** (`1,764` false alarms) to **`0.593`** (`124` false alarms) — before any dynamic thresholding or retraining.
2. **A 0.63-second closed-form linear model keeps up with 7.4 CPU-hour LSTMs.** Its lead is small: under the same `causal_adaptive` rule the LSTM is level on ESA $F_{0.5}$ (`0.731 ± 0.010` vs `0.728`), and on the 59 calibratable channels `telemanom` is level on VUS-PR (`0.467 ± 0.009` vs `0.466`). Across all 81 channels on Apple M1:
   - **`ar_ridge`** (`lags=100, alpha=100.0`, telemetry only, deterministic single run, **0.63 s** training, **0.25 µs/sample** inference, **3.3 KB** artifact) achieves the **#1 threshold-free VUS-PR** (`0.479` causal, `0.476` batch; constant all-zero baseline = `0.130`) and **#1 strictly causal ESA-ADB $F_{0.5}$** (`0.742`, unadjusted Point F1 `0.467`, `FP=13` under `causal_evt`).
   - **`sub_pca`** (deterministic, **0.65 s** training, **3.2 KB**) achieves the **#1 `telemanom_batch` ESA $F_{0.5}$** (`0.810`, `FP=6`).
   - **`tcn`** (lightweight Causal Dilated 1D-CNN, 3 seeds on MPS, **6.4 min/seed**, **28.9 KB**) matches 1-hour LSTM (`0.720 vs 0.716` Event F1 batch, higher Point F1 `0.342 vs 0.322`) at **9.5× faster training** and **7.9× smaller weights**.
3. **Non-causal batch thresholding carries a hidden timing cost.** Using ESA-ADB's asymmetric timing quality curve (**ADTQC**): among the top-6 detectors, `telemanom_batch` produces **`39.9%–52.0%` premature alarm starts** (from `±100` backward dilation; `isolation_forest` is `20.0%`) and **94–121 sample** median decision latency (3-seed means; `baseline` is `129`; `ADTQC = 0.242–0.349`). Strictly causal `causal_adaptive` cuts premature alarms to **`6.7%–13.3%`** (`lstm`: `6.7%`, `telemanom`: `7.3%`, `tcn`: `9.2%`, `arx_ridge`: `11.7%`, `sub_pca`: `11.8%`, `ar_ridge`: `13.3%`) and halves latency (**46–50.5 samples** for top-5, `61` for `sub_pca`; `ADTQC = 0.383–0.485`, Alarming Precision **`0.944–0.984`**).

## Headline Results (All 81 Channels, Unadjusted Metrics)

Full 9 × 5 matrix, 59-channel calibratable subset, PA%K diagnostic curve, and per-seed breakdown live in [`reports/benchmark/factorial_matrix.md`](reports/benchmark/factorial_matrix.md) and [`EXPERIMENTS.md`](EXPERIMENTS.md).

### Strictly Causal Online Engines (`causal_adaptive` & `causal_evt`, zero future lookahead)

| Detector | Rule | Seeds | ESA Event F0.5 | Event F1 | TP/104 | FP | Alarming P | ADTQC (dec) | VUS-PR | Point F1 | Med dec lat |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `ar_ridge` | `causal_evt` (`q=1e-4`) | 1 | **0.742** | 0.655 | 57 | 13 | 0.966 | 0.457 | — | **0.467** | 47 |
| `arx_ridge` | `causal_evt` (`q=1e-4`) | 1 | 0.694 | 0.667 | 65 | 26 | 0.942 | 0.466 | — | **0.471** | 48 |
| `lstm` | `causal_adaptive` | 3 | 0.731 ± 0.010 | 0.664 ± 0.008 | 60 ± 1 | 17 ± 2 | 0.963 ± 0.008 | **0.485 ± 0.019** | 0.448 ± 0.002 | 0.264 ± 0.006 | 48 |
| `telemanom` | `causal_adaptive` | 3 | 0.728 ± 0.026 | **0.680 ± 0.021** | 64 ± 2 | 20 ± 3 | 0.965 ± 0.008 | 0.432 ± 0.011 | 0.467 ± 0.007 | 0.263 ± 0.011 | 49 |
| `ar_ridge` | `causal_adaptive` | 1 | 0.728 | 0.663 | 60 | 17 | **0.984** | 0.438 | **0.479** | 0.243 | 50 |
| `arx_ridge` | `causal_adaptive` | 1 | 0.714 | 0.656 | 60 | 19 | **0.984** | 0.454 | 0.467 | 0.247 | 46 |
| `tcn` | `causal_adaptive` | 3 | 0.713 ± 0.030 | 0.661 ± 0.018 | 61 ± 2 | 20 ± 5 | 0.949 ± 0.007 | 0.461 ± 0.007 | 0.434 ± 0.004 | 0.271 ± 0.005 | 46 |
| `sub_pca` | `causal_adaptive` | 1 | 0.657 | 0.583 | 51 | 20 | 0.944 | 0.383 | 0.418 | 0.224 | 61 |
| `isolation_forest` | `causal_adaptive` | 3 | 0.636 ± 0.018 | 0.489 ± 0.017 | 37 ± 2 | 9 ± 1 | 1.000 ± 0.000 | 0.275 ± 0.035 | 0.302 ± 0.007 | 0.224 ± 0.036 | 44 |
| `baseline` | `causal_adaptive` | 1 | 0.507 | 0.531 | 60 | 62 | 0.811 | 0.301 | 0.385 | 0.221 | 46 |
| `robust_ewma` | `causal_adaptive` | 1 | 0.450 | 0.508 | 67 | 93 | 0.770 | 0.396 | 0.418 | 0.237 | 44 |

*(Note: `n_seeds=1` rows are deterministic closed-form/statistical models with zero seed variance. VUS-PR is computed per unique score stream — `causal_evt` shares the causal EWMA-60 stream with `causal_adaptive`. `causal_evt` is a fixed-margin drift-baseline POT/EVT threshold fitted once on validation residuals without online GPD refitting.)*

### Ablation 1: Confound Decomposition (seed 42, same saved reference LSTM weights in rows 1–7)

| Step | Event F1 | Event F0.5 | TP/104 | FP | Point F1 | Premature % | ADTQC (dec) | Med dec lat |
|---|---|---|---|---|---|---|---|---|
| 1. Reference LSTM (`span=30, static_raw`) | 0.099 | 0.064 | 97 | 1764 | 0.387 | 22.7% | 0.498 | 16 |
| 2. + causal persistence (`static_matched`) | **0.593** | 0.488 | 96 | 124 | 0.342 | 41.7% | 0.314 | 14 |
| 3. + `causal_adaptive` (`span=30, wf=0`) | 0.677 | 0.721 | 64 | 21 | 0.254 | **4.7%** | 0.452 | 45 |
| 4. + `causal_adaptive` (`span=60, wf=0`) | 0.670 | 0.743 | 60 | 15 | 0.258 | 6.7% | 0.463 | 46 |
| 5. Reference LSTM + `telemanom_batch` (`span=30, wf=0`) | 0.718 | 0.695 | 79 | 37 | 0.339 | 44.3% | 0.296 | 99 |
| 6. + smoothing `span=105` (`wf=0`) | 0.693 | 0.767 | 62 | 13 | 0.310 | 40.3% | 0.332 | 119 |
| 7. + `warmup_fill=250` (exact v1 `lstm_dynamic`) | 0.704 | 0.780 | 63 | 12 | 0.317 | 39.7% | 0.327 | 119 |
| 8. Telemanom-aligned LSTM (`span=105, wf=250`) | 0.725 | 0.761 | 70 | 19 | 0.343 | 52.9% | 0.339 | 84 |

### Measured Compute Efficiency (Apple M1, 81 Channels)

| Detector | Train time (81 ch) | Infer (µs/sample) | Peak alloc (MB) | Model size P-1 (KB) |
|---|---|---|---|---|
| `baseline` | 0.06 s | 0.21 | 0.472 | 0.3 |
| `ar_ridge` | **0.63 s** | **0.25** | 6.672 | **3.3** |
| `sub_pca` | **0.65 s** | **0.33** | 13.100 | **3.2** |
| `robust_ewma` | 0.69 s | 1.70 | 13.228 | 0.3 |
| `arx_ridge` | 0.92 s | 0.69 | 19.178 | 4.4 |
| `isolation_forest` | 21.10 s | 8.80 | 2.849 | 2494.0 |
| `tcn` (MPS) | 386.66 s | 132.14 | 11.950 | 28.9 |
| `lstm` (CPU) | 3,674.86 s | 183.22 | 19.697 | 227.3 |
| `telemanom` (CPU) | 26,568.00 s | 503.32 | 48.992 | 344.6 |

## Architecture

```mermaid
flowchart LR
    Raw["NASA SMAP/MSL (.npy, SHA-256 verified)"] --> Split["Chronological 80/20 Train/Val Split"]
    Split --> Det["9 Detectors (Statistical / AR(X)-Ridge / Sub-PCA / IForest / TCN / LSTM / Telemanom)"]
    Det --> Rules["5 Decision Engines (static_raw / static_matched / causal_evt / causal_adaptive / telemanom_batch)"]
    Rules --> Eval["Modern Metrics (VUS-PR, ESA F0.5, Alarming P, ADTQC, Affiliation, PA%K)"]
    Rules --> Stream["StreamingMonitor (NaN imputation, stale suppression, flatline, KS drift)"]
    Stream --> Attr["Grounded Attribution (excursion, residual, ARX weights, cmd transitions -> MD/JSON)"]
    Eval --> UI["7-Page Streamlit Mission-Ops Lab (offline fresh-clone ready)"]
    Attr --> UI
```

## Quick Start (No Download Required)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/dashboard.py
```

The dashboard works immediately from committed artifacts under `reports/benchmark/` and `reports/showcase/` (7 showcase channels with forecasts, causal adaptive predictions, and batch predictions). Saved model weights are gitignored.

## Reproduce Everything

```bash
# 1. Data acquisition (SHA-256 verified HF mirror) & validation
python -m src.cli download && python -m src.cli validate

# 2. Tests & artifact consistency verification
python -m pytest -q
python scripts/verify_artifacts.py

# 3. v2 Fast Classical / Linear / Subspace baselines (~4 s CPU for all 81 channels)
python -m src.cli all --config configs/classical_v2.yaml

# 4. v2 Lightweight Causal Dilated TCN (3 seeds, ~6 min/seed on Apple MPS)
python -m src.cli all --config configs/tcn_v2.yaml
python -m src.cli all --config configs/tcn_v2_seed1.yaml
python -m src.cli all --config configs/tcn_v2_seed2.yaml

# 5. Full 9x5 factorial benchmark, fault-injection resilience suite & offline showcase
python -m src.cli factorial
python -m src.cli resilience --run classical_v2 --method arx_ridge
python -m src.cli compare && python -m src.cli showcase
```

*(Reference v1 runs `full*`, `lstm_dynamic*`, and `telemanom*` are preserved untouched.)*

## Key Documentation
- [`EXPERIMENTS.md`](EXPERIMENTS.md) — Complete experimental log (v1 + v2 factorial, PA%K, command ablation, LCO, resilience)
- [`docs/case_study.md`](docs/case_study.md) — Engineering decisions, negative results, and trade-offs
- [`docs/research_evidence.md`](docs/research_evidence.md) — Primary-source literature review (Telemanom, Wu & Keogh, PA%K, Affiliation, VUS-PR, TSB-AD, ESA-ADB, SPOT/DSPOT)
- [`docs/portfolio_kit.md`](docs/portfolio_kit.md) — Resume bullets, 60s pitch, 10 technical interview Q&As, demo walkthrough
- [`docs/limitations.md`](docs/limitations.md) & [`docs/dataset.md`](docs/dataset.md) — Dataset quirks, leakage disclosure, provenance

## Limitations
- The benchmark authors min-max scaled channels using test-set statistics (unremovable upstream leakage shared by all methods).
- 22 of 81 channels cannot be calibrated (19 are constant during training, 3 more have a flat validation segment); static calibration collapses near 0, so both 81-channel and 59-calibratable-channel subsets are reported.
- Command indicators are mission-dependent (helped MSL recall under `telemanom_batch`, hurt `static_raw` false alarms overall).
- `causal_evt` (fixed-margin drift-baseline POT/EVT, `q=1e-4`, no online GPD refit) excelled on regularized linear residuals (`ar_ridge` `F0.5=0.742`) but produced more false alarms on non-stationary neural residuals (`tcn` `FP=54`).
- `PA%0` (classical point adjustment) is computed **strictly as an inflation diagnostic** (`baseline` hits `PA%0=0.772` vs `PA%100=0.237`). Never used as a headline metric.

## References & License
- Hundman et al., *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018 ([arXiv:1802.04431](https://arxiv.org/abs/1802.04431))
- Siffer et al., *Anomaly Detection in Streams with Extreme Value Theory*, KDD 2017 ([hal-01640325](https://hal.science/hal-01640325))
- Wu & Keogh, *Current Time Series Anomaly Detection Benchmarks are Flawed*, TKDE 2021 ([arXiv:2009.13807](https://arxiv.org/abs/2009.13807))
- Kim et al., *Towards a Rigorous Evaluation of Time-Series Anomaly Detection*, AAAI 2022 ([arXiv:2109.05257](https://arxiv.org/abs/2109.05257))
- Huet et al., *Local Evaluation of Time Series Anomaly Detection Algorithms*, KDD 2022 ([arXiv:2206.13167](https://arxiv.org/abs/2206.13167))
- Paparrizos et al., *Volume Under the Surface*, VLDB 2022 ([PVLDB 15(11)](https://www.vldb.org/pvldb/vol15/p2774-paparrizos.pdf))
- Liu & Paparrizos, *The Elephant in the Room: Towards A Reliable Time-Series Anomaly Detection Benchmark (TSB-AD)*, NeurIPS 2024
- Kotowski et al., *European Space Agency Benchmark for Anomaly Detection in Satellite Telemetry (ESA-ADB)*, 2024–2025 ([arXiv:2406.17826](https://arxiv.org/abs/2406.17826))

Code is MIT licensed ([`LICENSE`](LICENSE)). Data is © Caltech under BSD-3-clause-style terms and downloaded separately via SHA-256 verified mirror; the only telemetry committed here is the 7 test-file excerpts in `reports/showcase/` used by the offline app.
