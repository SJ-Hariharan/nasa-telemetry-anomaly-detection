# Project State — Spacecraft Telemetry Anomaly Lab v2

Persistent execution record on branch `upgrade/causal-benchmark-v2` (from `master` @ `57ce725`).

## Phase Tracker
- [x] **Phase 1**: Branch setup, `docs/project_state.md`, `docs/research_evidence.md`
- [x] **Phase 2**: Modern evaluation metrics (`src/evaluation/modern_metrics.py`: VUS-PR, PA%K, Affiliation, ESA-ADB) + unit tests
- [x] **Phase 3**: New detectors (`src/models/classical.py`, `src/models/tcn.py`) + strictly causal engines (`src/models/causal_threshold.py`) + integration + causality tests
- [x] **Phase 4**: Streaming engine, attribution, fault injection (`src/streaming/`) + `predict.py` missing-data flag + tests
- [x] **Phase 5**: `classical_v2` (3.9s CPU), 3-seed `tcn_v2*` (~6 min/seed MPS), full 9×5 `factorial` benchmark (with fixed LSTM z-unit threshold), `resilience` suite, and `showcase` rebuild
- [x] **Phase 6**: Upgraded 7-page mission-ops dashboard + real browser QA across all 7 pages + polish fixes
- [x] **Phase 7**: `scripts/verify_artifacts.py`, full `pytest -q`, Independent Adversarial Review & fixes (C1 VUS-PR fix + M1–M5 fixed & re-verified)
- [x] **Phase 8**: Docs synced, logical commits on `upgrade/causal-benchmark-v2`, push to `origin`

## Verified Experiment Registry
| Run / Artifact | Config / Command | Runtime | Failures | Key Result |
|---|---|---|---|---|
| `classical_v2` | `configs/classical_v2.yaml` | 3.9 s CPU | 0 | `ar_ridge`: PR-AUC `0.490`, ROC-AUC `0.709` |
| `tcn_v2` (seed 42) | `configs/tcn_v2.yaml` | ~6.5 min MPS | 0 | ROC-AUC `0.697`, PR-AUC `0.452`, cal ptF1 `0.468` |
| `tcn_v2_seed1` | `configs/tcn_v2_seed1.yaml` | ~6.4 min MPS | 0 | ROC-AUC `0.685`, PR-AUC `0.455`, cal ptF1 `0.442` |
| `tcn_v2_seed2` | `configs/tcn_v2_seed2.yaml` | 374.4 s MPS | 0 | ROC-AUC `0.684`, PR-AUC `0.444`, cal ptF1 `0.455` |
| `factorial_matrix` | `python -m src.cli factorial` | 203 s CPU | 0 | Fixed LSTM z-unit threshold; Row 1 exact match (`0.099`, `TP=97`, `FP=1764`) |
| `resilience` | `python -m src.cli resilience` | <5 s CPU | 0 | 48 trials (8 ch × 6 faults), 0 crashes, 100% quality flags on dropout/flatline |
| `showcase` | `python -m src.cli showcase` | <5 s CPU | 0 | 7 channels (`5.1 MB` parquet committed, `1.3 MB` models gitignored) |
