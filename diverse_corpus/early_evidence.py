#!/usr/bin/env python3
"""Early hint, from recordings we already have: does learning from more programs help?

    python -m diverse_corpus.early_evidence        # about a minute on 4 cores

Uses only the calibration runs of the H200 campaign: 4 training and 8 other programs.
Each test scores one training program against two other programs, none of them seen.
Those three stay fixed while the number of programs learned from changes.
"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

from diverse_corpus.evaluate import COLUMNS, OLD

TRAIN = ["bert", "mlp", "qwen", "resnet"]
OTHER = ["nbody", "cupy_montecarlo", "qiskit_aer", "cufft", "render", "phi3", "whisper", "wav2vec2"]


def one(job):
    target, against, trainers, others = job
    d = pd.read_parquet(OLD / "training_windows.parquet", filters=[("source", "==", "h200"), ("programs", "not in", ["idle"])])
    alone, y = ~d.programs.str.contains(";"), d.truth.eq("ml_training")
    rows = d[alone & d.fit & d.programs.isin([*trainers, *others])]
    model = RandomForestClassifier(100, min_samples_leaf=2, random_state=0, class_weight="balanced", n_jobs=1)
    model.fit(rows[COLUMNS].fillna(0).to_numpy("float32"), rows.truth.eq("ml_training"))
    yes, no = (model.predict_proba(d.loc[pick, COLUMNS].fillna(0).to_numpy("float32"))[:, 1]
               for pick in (alone & y & d.programs.eq(target), alone & d.programs.isin(against)))
    return dict(target=target, trainers=len(trainers), others=len(others), auc=roc_auc_score(np.r_[np.ones(len(yes)), np.zeros(len(no))], np.r_[yes, no]),
                caught=(yes > np.quantile(no, .99)).mean())


def main():
    rng, jobs = np.random.default_rng(0), []
    pairs = list(itertools.combinations(OTHER, 2))
    for target in TRAIN:
        rest = [t for t in TRAIN if t != target]
        for i in rng.choice(len(pairs), 14, replace=False):
            left = [o for o in OTHER if o not in pairs[i]]
            jobs += [(target, pairs[i], list(rng.choice(rest, k, replace=False)), left) for k in (1, 2, 3)]
            jobs += [(target, pairs[i], rest, list(rng.choice(left, k, replace=False))) for k in (1, 2, 4)]
    with ProcessPoolExecutor(4) as pool:
        out = pd.DataFrame(pool.map(one, jobs, chunksize=4))
    mean = lambda d, by: d.groupby([by, "target"])[["caught", "auc"]].mean().groupby(by).mean().round(2)
    print("Training programs learned from (with 6 others):\n", mean(out[out.others == 6], "trainers"))
    print("Other programs learned from (with 3 training):\n", mean(out[out.trainers == 3], "others"))
    print(out[(out.trainers == 3) & (out.others == 6)].groupby("target")[["caught", "auc"]].mean().round(2))


if __name__ == "__main__":
    main()
