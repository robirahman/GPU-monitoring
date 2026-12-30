#!/usr/bin/env python3
"""Fit and freeze the two detectors that the new-workload pilot will test.

    UNSEEN_WORK=<folder holding work/windows.parquet> python detectors/pilot_2026-12-30/fit.py

Run once, before any pilot recording exists. Afterwards only score.py is used.
The window cache comes from docs/unseen_workloads_2026-12-26/scripts/build_win.py.

  all       one random forest on every feature
  average   mean of that forest's training probability and that of a second
            forest on shape-only features (no absolute memory, power or
            utilization levels)

Each threshold gives 1% window false alarms on the October 13 predictions, where
every window was scored by a forest that never saw its workload family. The
frozen forests are then fitted on all families together.
"""
import hashlib
import json
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from classifier.multinode_features import stage2_mask_multinode
from classifier.rebuttal_analysis.multinode_family_holdout import load_multinode
from classifier.rebuttal_analysis.paired_family_lofo import fold_plan
from classifier.threeway_improved import get_feature_cols
from classifier.workload_labels import LABEL_SCHEMA_VERSION, SCOPE, canonical_workload

FALSE_ALARM_RATE = 0.01
KEY = ["job_id", "window_start"]
OCTOBER = "docs/followup_evaluation_2026-10-13/artifacts/mechanism_paired.predictions.parquet"
SHAPE = "docs/unseen_workloads_2026-12-26/shape_only.predictions.parquet"


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def program(label):
    """Workload name without the hardware-scope prefix (s16_, tpuT8_, ...)."""
    return SCOPE.sub("", canonical_workload(label)).lower()


def thresholds():
    """Thresholds from predictions made without the scored workload family."""
    held = pd.read_parquet(OCTOBER)
    held = held[held.arm == "full"]
    held = held.merge(pd.read_parquet(SHAPE)[KEY + ["p_training"]], on=KEY,
                      suffixes=("", "_shape"), validate="1:1")
    training = held.truth.eq("ml_training").to_numpy()
    scores = {"all": held.p_training.to_numpy(),
              "average": ((held.p_training + held.p_training_shape) / 2).to_numpy()}
    out = {}
    for name, p in scores.items():
        cut = float(np.quantile(p[~training], 1 - FALSE_ALARM_RATE))
        out[name] = dict(threshold=cut,
                         heldout_window_recall=float((p[training] > cut).mean()),
                         heldout_window_false_alarms=float((p[~training] > cut).mean()))
    return out, len(held)


def main():
    if (HERE / "frozen.json").exists():
        raise SystemExit("frozen.json exists. These detectors are frozen; use a new folder.")
    cuts, heldout_rows = thresholds()
    windows = load_multinode(os.environ["UNSEEN_WORK"] + "/work/windows.parquet")
    windows = windows.sort_values(KEY).reset_index(drop=True)
    windows, folds = fold_plan(windows)
    columns = np.asarray(get_feature_cols(windows))
    subsets = {"all": columns, "shape": columns[stage2_mask_multinode(columns)]}
    y = windows.threeway_label.astype(str).to_numpy()
    record = dict(
        frozen_on="2026-12-30", sklearn=sklearn.__version__, numpy=np.__version__,
        label_schema=LABEL_SCHEMA_VERSION, window_seconds=30, stride_seconds=15,
        flag_rule="training probability > threshold", detectors=cuts,
        heldout_rows=heldout_rows, sources={p: sha256(p) for p in (OCTOBER, SHAPE)},
        training=dict(windows=len(windows), jobs=int(windows.job_id.nunique()),
                      families=sorted(windows.family.unique()),
                      programs=sorted(windows.workload_label.map(program).unique()),
                      classes=pd.Series(y).value_counts().to_dict()),
        models={})
    for name, cols in subsets.items():
        X = windows[list(cols)].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestClassifier(300, max_features=0.3, min_samples_leaf=2,
                                   random_state=0, n_jobs=-1)).fit(X, y)
        path = HERE / f"{name}.joblib"
        joblib.dump(dict(columns=list(cols), model=model), path, compress=("xz", 3))
        record["models"][name] = dict(file=path.name, sha256=sha256(path), features=len(cols),
                                      training_matrix_sha256=hashlib.sha256(X.tobytes()).hexdigest())
        print(name, X.shape, path.stat().st_size // 1024, "KB", flush=True)
    (HERE / "frozen.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
