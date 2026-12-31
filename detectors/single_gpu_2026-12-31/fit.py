#!/usr/bin/env python3
"""Fit and freeze the detector that compare.py picked: one forest on the H200 recordings.

    python detectors/single_gpu_2026-12-31/fit.py

The threshold is the level that 1% of non-training windows exceed when their
programs were left out of training ("unseen" in heldout.parquet).
"""
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

import joblib
import numpy as np
import pandas as pd
import sklearn

from compare import META, cut, fit_forest

CHOSEN = "h200, forest"


def main():
    if (HERE / "frozen.json").exists():
        raise SystemExit("frozen.json exists. This detector is frozen; use a new folder.")
    best = pd.read_csv(HERE / "comparison.csv").query("test == 'unseen'").sort_values("recall").iloc[-1]
    if best.detector != CHOSEN:
        raise SystemExit(f"the rule picks {best.detector}")
    held = pd.read_parquet(HERE / "heldout.parquet")
    training = held.truth.eq("ml_training")
    threshold = cut(held.loc[(held.test == "unseen") & ~training, CHOSEN])
    known = held[held.test == "known"]
    table = pd.read_parquet(HERE / "training_windows.parquet")
    columns = [c for c in table if c not in META]
    rows = table[(table.source == "h200") & table.fit]
    joblib.dump(dict(columns=columns, model=fit_forest(rows, columns)), HERE / "detector.joblib", compress=("xz", 6))
    share = lambda part: round(float((part[CHOSEN] > threshold).mean()), 4)
    record = dict(frozen_on="2026-12-31", sklearn=sklearn.__version__, numpy=np.__version__, gpu="NVIDIA H200",
                  window_seconds=30, stride_seconds=15, flag_rule="training probability > threshold",
                  threshold=threshold, fitted_windows=len(rows), fitted_runs=int(rows.run_id.nunique()),
                  programs=sorted({p for x in rows.programs for p in x.split(";")}),
                  at_threshold=dict(known_programs_caught=share(known[known.truth == "ml_training"]),
                                    known_programs_false_alarms=share(known[known.truth != "ml_training"]),
                                    unseen_programs_caught=share(held[(held.test == "unseen") & training])),
                  sha256={f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                          for f in ("detector.joblib", "training_windows.parquet")})
    (HERE / "frozen.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
