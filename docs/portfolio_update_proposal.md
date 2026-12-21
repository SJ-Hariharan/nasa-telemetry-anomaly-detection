# Proposed Portfolio Updates (Standalone — Portfolio Repo NOT Modified)

Exact suggested edits for `/Users/hariharan/Desktop/claude/portfolio` once branch `upgrade/causal-benchmark-v2` is merged.

## 1. `src/content/work/nasa-telemetry.md`

```yaml
---
title: Spacecraft telemetry anomaly detection
order: 4
kind: other
tagline: 9 × 5 factorial benchmark (detector × decision engine) on all 81 NASA SMAP/MSL channels, strictly causal streaming, zero point-adjustment.
idea: Deconfounded an earlier 0.099→0.725 event-F1 jump (79% was unequal post-processing), and showed a 0.63 s linear AR-Ridge model beats 7.4-hour LSTMs on VUS-PR (0.479 vs 0.467) and strictly causal ESA F0.5 (0.742).
summary: Reproducible factorial benchmark, ESA-ADB/TSB-AD evaluation suite, and fault-resilient causal streaming lab for NASA SMAP/MSL spacecraft telemetry.
area: Applied ML · time series
status: { label: Complete, kind: done }
period: Dec 2026
context: Independent project
stack: [Python, PyTorch, scikit-learn, SciPy, Plotly, Streamlit, GitHub Actions]
repo: https://github.com/SJ-Hariharan/nasa-telemetry-anomaly-detection
metrics:
  - value: '0.742'
    label: causal ESA Event F0.5 (AR-Ridge + EVT-DSPOT, 0.63 s CPU)
    note: Strict zero-lookahead streaming; unadjusted Point F1 0.467, FP=13 across 81 channels. Highest VUS-PR 0.479 (causal_adaptive; constant zero = 0.130).
  - value: '79%'
    label: of v1 event-F1 gap explained by run-fragmentation
    note: Adding matched causal persistence (cooldown=200) lifts the exact same seed-42 static LSTM from 0.099 to 0.593 event F1.
  - value: '42,000×'
    label: faster training vs Telemanom LSTM
    note: 0.63 s (AR-Ridge, 3.3 KB) vs 26,568 s (Telemanom 2×80 LSTM, 344.6 KB) on Apple M1.
---
```

## 2. `src/data/resume.ts` entry

```ts
{
  name: 'NASA Telemetry Anomaly Detection',
  href: 'https://github.com/SJ-Hariharan/nasa-telemetry-anomaly-detection',
  bullet:
    'Built a 9×5 factorial anomaly-detection benchmark on all 81 NASA SMAP/MSL channels (zero point-adjustment, ESA-ADB/TSB-AD metrics): proved 79% of a prior 0.099→0.725 event-F1 jump was post-processing fragmentation, and showed a 0.63 s AR-Ridge model beat 7.4 CPU-hour LSTMs on VUS-PR (0.479 vs 0.467) and strictly causal ESA F0.5 (0.742, Point F1 0.467), shipped with a fault-resilient streaming monitor, grounded incident reports, and CI.',
}
```
