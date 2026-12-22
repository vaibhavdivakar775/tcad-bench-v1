"""Compute 90% split conformal coverage for the saved original ensemble."""
import json
from pathlib import Path
import numpy as np
rows = json.loads(Path(__file__).with_name("study_rows_v1.1.json").read_text())["rows"]
cal = rows["calibration"]
assert len(cal) == 1000
for method in ("ens", "cert", "projected"):
    q = sorted(r["true"] / r[method] for r in cal)[900]
    for split, records in rows.items():
        if split == "calibration":
            continue
        delta = np.array([q * r[method] - r["true"] for r in records])
        assert len(delta) == 500 and np.all(np.isfinite(delta))
        loss = np.maximum(0.1 * delta, -0.9 * delta)
        print(method, split, f"{np.mean(delta >= 0):.1%}", f"{loss.mean():.6f}")
