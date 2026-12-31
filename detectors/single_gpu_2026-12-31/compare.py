#!/usr/bin/env python3
"""Compare ways to retrain the single-GPU detector, on H200 calibration and pilot runs only.

    python detectors/single_gpu_2026-12-31/compare.py        # about 6 minutes on 4 cores

Each H200 window is scored twice by detectors that never saw it:
  unseen   its programs are left out of training, in the older recordings too
  known    its recording is left out, but other recordings of its programs stay
Rule fixed before any result: pick the highest recall in "unseen", averaged over
the four training programs, at the threshold where 1% of other windows are flagged.
Writes heldout.parquet (one row per window and test) and comparison.csv.
"""
import os
import pathlib
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from classifier.threeway_improved import compute_sample_weights
from classifier.twostage import TwoStageClassifier, stage2_feature_mask

META = ["source", "run_id", "window_start", "gpu_name", "kind", "group", "programs", "truth", "fit"]
UNSEEN = {"bert": "bert phi3 whisper cufft", "qwen": "qwen phi3 whisper cufft",
          "resnet": "resnet phi3 whisper cufft", "mlp": "mlp wav2vec2 render",
          "hpc": "nbody cupy_montecarlo", "sim": "qiskit_aer idle"}
TRAINERS = ("bert", "mlp", "qwen", "resnet")
FALSE_ALARMS = 0.01


def forest():
    return RandomForestClassifier(100, min_samples_leaf=2, max_features="sqrt", random_state=0, n_jobs=1)


def matrix(rows, columns):
    return rows[columns].fillna(0).to_numpy("float32")


def fit_forest(rows, columns):
    y = rows.truth.eq("ml_training").to_numpy()
    weight = compute_sample_weights(y, groups=rows.group.to_numpy(), beta=.9999)
    return forest().fit(matrix(rows, columns), y, sample_weight=weight)


def fit_two_stage(rows, columns):
    model = TwoStageClassifier()
    model._make_head = lambda *_: forest()
    return model.fit(matrix(rows, columns), rows.truth.to_numpy(), groups=rows.group.to_numpy(), feature_cols=columns)


def one(task):
    test, name = task
    table = pd.read_parquet(HERE / "training_windows.parquet")
    columns = [c for c in table if c not in META]
    shape = [c for c, keep in zip(columns, stage2_feature_mask(columns)) if keep]
    h200 = table.source.eq("h200")
    if test == "unseen":
        held, sets = set(UNSEEN[name].split()), [set(p.split(";")) - {""} for p in table.programs]
        out = pd.Series([bool(p & held) for p in sets])
        if "idle" in held:
            out |= table.group.isin(["idle", "idle_h"])
        scored = h200 & [bool(p) and p <= held for p in sets]      # overlaps with another program are left out
    else:
        scored = out = h200 & [zlib.crc32(r.encode()) % 5 == int(name) for r in table.run_id]
    rows, target = table[~out & table.fit], table[scored]
    p = lambda model, cols: model.predict_proba(matrix(target, cols))[:, 1]
    result = target[META].assign(test=test)
    for data, part in (("older", rows[rows.source == "older"]), ("both", rows), ("h200", rows[rows.source == "h200"])):
        result[f"{data}, forest"] = p(fit_forest(part, columns), columns)
        if data != "h200":
            result[f"{data}, two-stage"] = p(fit_two_stage(part, columns), columns)
    result["both, shape only"] = p(fit_forest(rows, shape), shape)
    result["both, average"] = (result["both, forest"] + result["both, shape only"]) / 2
    return result


def cut(p):
    return float(np.quantile(p, 1 - FALSE_ALARMS))


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tasks = [("unseen", n) for n in UNSEEN] + [("known", str(k)) for k in range(5)]
    with ProcessPoolExecutor(4) as pool:
        parts = pd.concat(pool.map(one, tasks), ignore_index=True)
    # Phi-3, Whisper and cuFFT windows are scored in three "unseen" groups: keep one at random.
    key = ["test", "run_id", "window_start"]
    held = parts.sample(frac=1, random_state=0).drop_duplicates(key).sort_values(key).reset_index(drop=True)
    held.to_parquet(HERE / "heldout.parquet", index=False, compression="zstd")
    rows = []
    for test, part in held.groupby("test"):
        yes, no = part[part.truth == "ml_training"], part[part.truth != "ml_training"]
        trainer = yes.programs.map(lambda p: next(x for x in p.split(";") if x in TRAINERS))
        for name in [c for c in part if ", " in c]:
            caught = (yes[name] > cut(no[name])).groupby(trainer).mean()
            auc = [roc_auc_score(np.r_[np.ones(len(g)), np.zeros(len(no))], np.r_[g, no[name]])
                   for _, g in yes[name].groupby(trainer)]
            rows.append(dict(test=test, detector=name, recall=caught.mean(), auc=np.mean(auc), **caught))
    table = pd.DataFrame(rows).sort_values(["test", "recall"], ascending=[False, False]).round(3)
    table.to_csv(HERE / "comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
