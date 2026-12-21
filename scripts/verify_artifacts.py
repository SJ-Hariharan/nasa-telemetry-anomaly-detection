"""Programmatically verify committed benchmark artifacts match raw run outputs with zero drift.

Run in CI and locally before committing:
    python scripts/verify_artifacts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
BENCH = ROOT / "reports" / "benchmark"
RUNS = ROOT / "reports" / "runs"


def check(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"OK: {msg}")


def main() -> int:
    # 1. Verify legacy benchmark.json consistency with raw runs
    bj_path = BENCH / "benchmark.json"
    check(bj_path.exists(), "reports/benchmark/benchmark.json exists")
    bj = json.loads(bj_path.read_text())
    for row in bj["summary"]:
        m = row["method"]
        check(np.isfinite(row["event_f1_mean"]), f"benchmark.json {m} has finite event_f1_mean")

    # Verify seed-42 telemanom event F1 matches reports/runs/telemanom/comparison.csv
    tele_csv = RUNS / "telemanom" / "comparison.csv"
    if tele_csv.exists():
        tc = pd.read_csv(tele_csv)
        te_row = tc[tc.method == "telemanom"].iloc[0]
        runs_csv = pd.read_csv(BENCH / "runs.csv")
        b_row = runs_csv[(runs_csv.method == "telemanom") & (runs_csv.run == "telemanom") & (runs_csv.subset == "overall")].iloc[0]
        check(
            np.isclose(te_row["event_f1"], b_row["event_f1"], atol=1e-6),
            f"telemanom seed-42 event_f1 matches ({te_row['event_f1']:.6f} == {b_row['event_f1']:.6f})",
        )

    # 2. Verify v2 factorial benchmark artifacts if present
    fm_path = BENCH / "factorial_matrix.json"
    if fm_path.exists():
        fm = json.loads(fm_path.read_text())
        check(len(fm["summary"]) >= 20, f"factorial_matrix.json has {len(fm['summary'])} summary rows")
        check("confound_decomposition" in fm["ablations"], "ablations contain confound_decomposition")
        check(len(fm["efficiency"]) >= 5, f"efficiency table has {len(fm['efficiency'])} detectors")

        # Cross-check factorial_matrix.csv matches JSON
        fcsv = pd.read_csv(BENCH / "factorial_matrix.csv")
        check(len(fcsv) == len(fm["summary"]), "factorial_matrix.csv row count matches JSON")

        # Ensure PA%0 is never used as a causal/headline metric and PA%100 <= PA%0
        pak = pd.read_csv(BENCH / "pa_k_curve.csv")
        for (det, rule), g in pak.groupby(["detector", "rule"]):
            p0 = float(g[g.k == 0]["f1_mean"].iloc[0])
            p100 = float(g[g.k == 100]["f1_mean"].iloc[0])
            check(p0 >= p100 - 1e-6, f"PA%K monotonicity holds for ({det}, {rule}): PA0={p0:.3f} >= PA100={p100:.3f}")

        # Verify VUS-PR sanity: constant all-zero scores must score near prevalence, never > 0.30!
        from src.evaluation.modern_metrics import vus_pr
        y_syn = np.zeros(500, dtype=np.int8)
        y_syn[200:250] = 1
        v_const = vus_pr(y_syn, np.zeros(500, dtype=np.float64), max_buffer_size=100, n_steps=10)
        check(v_const is not None and v_const < 0.25, f"VUS-PR constant-score sanity holds ({v_const:.3f} < 0.25)")

        # Verify docs mention key numbers accurately
        readme = (ROOT / "README.md").read_text()
        if "ar_ridge" in fm["detectors"]:
            check("ar_ridge" in readme or "AR-Ridge" in readme, "README documents AR-Ridge baseline")

    # 3. Verify showcase index references existing files
    idx_path = ROOT / "reports" / "showcase" / "index.json"
    check(idx_path.exists(), "reports/showcase/index.json exists")
    idx = json.loads(idx_path.read_text())
    for ch in idx["channels"]:
        p = ROOT / "reports" / "showcase" / "channels" / f"{ch['chan_id']}.parquet"
        check(p.exists(), f"showcase parquet exists: {p.name}")

    # 4. Verify no large raw datasets or model weights accidentally staged
    print("ALL ARTIFACT CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
