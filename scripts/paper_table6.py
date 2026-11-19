#!/usr/bin/env python3
"""Table 6 (Appendix A.2): classifier comparison.

Published: RandomForest 98.21% +/- 0.84% / macro-F1 0.982, XGBoost 98.14% /
0.981, SVM-RBF 96.19% / 0.962, Logistic Regression 89.81% / 0.897.

Same corpus, windows, folds and seed as the headline, so the only thing varying
between rows is the estimator. SVM and logistic regression are scaled; trees
are not (scaling does nothing for them and would only slow it down).

    PYTHONPATH=. python3 scripts/paper_table6.py --group-by run_id
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from classifier.threeway_improved import get_feature_cols, workload_group  # noqa: E402
from scripts.regen_headline import FOLDS  # noqa: E402

CACHE = PROJECT_ROOT / "cache"


def estimators(svm_cap):
    out = [
        ("RandomForest", lambda: RandomForestClassifier(
            n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("LogisticRegression", lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))),
        ("SVM-RBF", lambda: make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced", random_state=42,
                cache_size=1000))),
    ]
    try:
        from xgboost import XGBClassifier
        out.insert(1, ("XGBoost", lambda: XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.1, n_jobs=-1,
            random_state=42, eval_metric="logloss", tree_method="hist")))
    except Exception as exc:
        print(f"  (xgboost unavailable: {exc})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=30.0)
    ap.add_argument("--group-by", default="run_id",
                    choices=["run_id", "job_id", "workload"])
    ap.add_argument("--svm-max", type=int, default=40000,
                    help="skip SVM above this many windows; it is O(n^2)")
    a = ap.parse_args()
    out = PROJECT_ROOT / f"docs/camera_ready_results_20261022/paper_table6_{a.group_by}.json"

    win = pd.read_parquet(CACHE / f"win_{int(a.window)}.parquet")
    feats = get_feature_cols(win)
    X = win[feats].astype(float).fillna(0.0).to_numpy(np.float32)
    y = (win.threeway_label == "ml_training").to_numpy(int)
    g = (workload_group(win.workload_label.values) if a.group_by == "workload"
         else win[a.group_by].astype(str).to_numpy())
    n = min(FOLDS, len(np.unique(g)))
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=42)
    folds = list(cv.split(X, y, g))
    print(f"{len(win):,} windows, {len(feats)} features, group_by={a.group_by}, "
          f"{n} folds", flush=True)

    rows = []
    for name, make in estimators(a.svm_max):
        if name == "SVM-RBF" and len(X) > a.svm_max:
            rows.append({"classifier": name, "accuracy": None, "macro_f1": None,
                         "note": f"skipped: {len(X):,} windows exceeds --svm-max "
                                 f"{a.svm_max:,}; SVM-RBF is O(n^2)"})
            print(f"  {name:20s} SKIPPED ({len(X):,} > {a.svm_max:,})", flush=True)
            continue
        t0, acc, f1s = time.time(), [], []
        for tr, te in folds:
            clf = make().fit(X[tr], y[tr])
            p = clf.predict(X[te])
            acc.append(float((p == y[te]).mean()))
            f1s.append(float(f1_score(y[te], p, average="macro")))
        rows.append({"classifier": name, "accuracy": float(np.mean(acc)),
                     "std": float(np.std(acc)), "macro_f1": float(np.mean(f1s)),
                     "fold_accuracies": [round(v, 6) for v in acc],
                     "seconds": round(time.time() - t0, 1)})
        print(f"  {name:20s} acc {np.mean(acc):.4f} +/- {np.std(acc):.4f}  "
              f"macro-F1 {np.mean(f1s):.4f}  [{time.time()-t0:.0f}s]", flush=True)

    out.write_text(json.dumps(
        {"table": 6, "window_sec": a.window, "group_by": a.group_by,
         "windows": int(len(win)), "folds": n, "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {out}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
