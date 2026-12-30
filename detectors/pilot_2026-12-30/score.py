#!/usr/bin/env python3
"""Score new recordings with the two frozen detectors. Nothing is fitted here.

    python detectors/pilot_2026-12-30/score.py WINDOWS.parquet [--out FOLDER]

WINDOWS.parquet comes from scripts/build_mn_window_cache.py (30 s windows, 15 s
stride, all hosts of a job pooled). The model files, versions and thresholds
must match frozen.json exactly, or the script stops.

Question fixed before the pilot: on programs neither detector was fitted on,
does "average" catch more training windows than "all" at the frozen thresholds,
and does each stay near 1% false alarms? Rates give every program equal weight,
and intervals resample whole programs, because windows from one program are not
independent. Results are also given for the programs whose mechanism is new:
QLoRA, for example, is a new program but LoRA was in the training data.
"""
import argparse
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import joblib
import numpy as np
import pandas as pd
import sklearn

from classifier.rebuttal_analysis.multinode_family_holdout import load_multinode
from classifier.workload_labels import SCOPE, canonical_workload, workload_family

FROZEN = json.loads((HERE / "frozen.json").read_text())


def load_models():
    if sklearn.__version__ != FROZEN["sklearn"]:
        raise SystemExit(f"scikit-learn {FROZEN['sklearn']} required, found {sklearn.__version__}")
    out = {}
    for name, meta in FROZEN["models"].items():
        raw = (HERE / meta["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise SystemExit(f"{meta['file']} does not match its frozen hash")
        out[name] = joblib.load(HERE / meta["file"])
    return out


def training_probability(bundle, windows):
    missing = [c for c in bundle["columns"] if c not in windows]
    if missing:
        raise SystemExit(f"{len(missing)} feature columns missing, e.g. {missing[:5]}. "
                         "Rebuild with scripts/build_mn_window_cache.py.")
    X = windows[bundle["columns"]].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32)
    model = bundle["model"]
    return model.predict_proba(X)[:, list(model.classes_).index("ml_training")]


def program(label):
    """Workload name without the hardware-scope prefix (s16_, tpuT8_, ...)."""
    return SCOPE.sub("", canonical_workload(label)).lower()


def score(windows):
    """One row per window: both probabilities and both flags."""
    models = load_models()
    p_all = training_probability(models["all"], windows)
    p_shape = training_probability(models["shape"], windows)
    keep = [c for c in ("job_id", "window_start", "window_end", "workload_label", "gpu_name",
                        "threeway_label", "label_source") if c in windows]
    out = windows[keep].copy()
    out["program"] = out.workload_label.map(program)
    out["family"] = out.workload_label.map(workload_family)
    out["new_program"] = ~out.program.isin(FROZEN["training"]["programs"])
    out["new_mechanism"] = ~out.family.isin(FROZEN["training"]["families"])
    for name, p in (("all", p_all), ("average", (p_all + p_shape) / 2)):
        out[f"p_{name}"] = p
        out[f"flag_{name}"] = p > FROZEN["detectors"][name]["threshold"]
    return out


def summarize(scored, draws=5000):
    """Mean over programs of the flagged share, for training and other windows."""
    truth = scored.threeway_label.eq("ml_training")
    rng, out = np.random.default_rng(0), dict(windows=len(scored), jobs=int(scored.job_id.nunique()))
    for title, part in (("recall", scored[truth]), ("false_alarms", scored[~truth])):
        table = part.groupby("program")[["flag_all", "flag_average"]].mean()
        out[f"{title}_programs"] = len(table)
        if table.empty:
            continue
        for name in ("all", "average"):
            out[f"{title}_{name}"] = round(float(table[f"flag_{name}"].mean()), 4)
        gain = (table.flag_average - table.flag_all).to_numpy()
        means = rng.choice(gain, (draws, len(gain))).mean(axis=1)
        out[f"{title}_gain"] = round(float(gain.mean()), 4)
        out[f"{title}_gain_95ci"] = np.quantile(means, [.025, .975]).round(4).tolist()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("windows")
    ap.add_argument("--out", type=pathlib.Path, help="folder for predictions and summary")
    ap.add_argument("--include-seen", action="store_true",
                    help="also count programs the detectors were fitted on (not a generalization test)")
    args = ap.parse_args()
    scored = score(load_multinode(args.windows))
    counted = scored if args.include_seen else scored[scored.new_program]
    dropped = sorted(set(scored.program) - set(counted.program))
    if dropped:
        print("left out, already in the training data:", ", ".join(dropped))
    if counted.empty:
        raise SystemExit("no windows from new programs")
    summary = dict(new_programs=summarize(counted))
    if counted.new_mechanism.any():
        summary["new_mechanisms_only"] = summarize(counted[counted.new_mechanism])
    print(json.dumps(summary, indent=1))
    truth = counted.threeway_label.eq("ml_training")
    table = counted.assign(training=truth).groupby(["program", "training"])[["flag_all", "flag_average"]]
    print(table.mean().round(3).assign(windows=table.size()).to_string())
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        scored.to_parquet(args.out / "predictions.parquet", index=False)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
