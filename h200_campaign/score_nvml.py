#!/usr/bin/env python3
"""Score the campaign's NVML recordings with the repo's saved single-GPU detector.

    python -m h200_campaign.score_nvml --partition calibration --out FOLDER
    python -m h200_campaign.score_nvml --partition test --out FOLDER
    python -m h200_campaign.score_nvml --partition test --out FOLDER --detector detectors/single_gpu_2026-12-31

Reads h200_campaign/nvml/<group>/<session>/<run>.parquet and the event logs under
data/h200_followup. A window (30 s, every 15 s) is training if an optimizer update
ran on the GPU inside it. The recordings are kept out of data/ on purpose: every
training script there reads all of data/, and the test programs must stay unseen.
Nothing is fitted. The detector's own decision is used first; the calibration
runs also set a threshold with 1% false alarms (threshold.json), and the test
runs are scored with that file as it stands. With --detector, a frozen forest and
its own threshold are used instead.
"""
import argparse
import gzip
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from classifier.model_store import load
from classifier.threeway_improved import sliding_windows

RUNS = ROOT / "data" / "h200_followup"
NVML = ROOT / "h200_campaign" / "nvml"
UPDATES = ("first_update_submitted", "warmup_end", "optimizer_update")


def truth(path):
    """Wall-clock seconds of every optimizer update (GPU time where recorded) and of the marker bursts."""
    updates, markers, refs = [], [], {}
    with gzip.open(path, "rt") as f:
        events = [json.loads(line) for line in f]
    for e in events:
        key = (e["stream"], e.get("pid"), e.get("gpu_ref"))
        if e["event"] == "gpu_time":
            refs[key] = (e["gpu_mono_ns"] + e["wall_ns"] - e["mono_ns"]) / 1e9
    for e in events:
        if e["event"] in UPDATES and e["stream"].startswith("workload"):   # servers log warmup_end too
            updates.append(refs.get((e["stream"], e.get("pid"), e.get("gpu_ref")), e["wall_ns"] / 1e9))
        elif e["event"] in ("marker_sequence_start", "marker_sequence_end"):
            markers.append(e["wall_ns"] / 1e9)
    return np.sort(updates), np.sort(markers).reshape(-1, 2)


def windows_of(recording):
    """Feature windows of one run, each with what was really running."""
    folder = RUNS / recording.relative_to(NVML).with_suffix("")
    manifest = json.loads((folder / "manifest.json").read_text())
    _, meta = load()
    raw = pd.read_parquet(recording)
    frame = raw.assign(ts=raw.req_wall_ns / 1e9, run_id=manifest["run_id"], gpu_name="NVIDIA H200 NVL",
                       workload_label=manifest["label"], threeway_label="unknown")
    out = sliding_windows(frame, meta["window_sec"], meta["stride_sec"],
                          run_level_mode=meta["run_level_mode"], work_events=None)
    if out.empty:
        return out
    updates, markers = truth(folder / "events.jsonl.gz")
    start, end = out.window_start.to_numpy(), out.window_end.to_numpy()
    seconds = np.unique(np.floor(updates))
    attack = manifest.get("attack") or {}
    return out.reindex(columns=[*meta["feature_cols"], "run_id", "window_start", "window_end"]).assign(
        session=manifest["session_id"], partition=manifest["partition"], label=manifest["label"],
        family=manifest["family"], collection=manifest.get("collection_type") or "pilot",
        attack=attack.get("strategy") or "",
        updates=np.searchsorted(updates, end) - np.searchsorted(updates, start),
        training_seconds=np.searchsorted(seconds, end) - np.searchsorted(seconds, start),
        marker=[bool(((markers[:, 0] < e) & (markers[:, 1] > s)).any()) for s, e in zip(start, end)])


def frozen(folder):
    """A frozen detector and its threshold, refused if the model file has changed."""
    record = json.loads((folder / "frozen.json").read_text())
    raw = (folder / "detector.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]["detector.joblib"]:
        raise SystemExit(f"{folder}/detector.joblib does not match its frozen hash")
    return joblib.load(folder / "detector.joblib"), record["threshold"]


def score(recordings, workers, folder=None):
    detector, meta = load()
    with ProcessPoolExecutor(workers) as pool:
        table = pd.concat(pool.map(windows_of, recordings), ignore_index=True)
    X = table[meta["feature_cols"]].fillna(0).to_numpy("float32")
    if folder:
        bundle, threshold = frozen(folder)
        p = bundle["model"].predict_proba(table[bundle["columns"]].fillna(0).to_numpy("float32"))[:, 1]
        return table.drop(columns=meta["feature_cols"]).assign(training=table.updates > 0, flag=p > threshold, p_training=p)
    said = detector.predict(X)
    return table.drop(columns=meta["feature_cols"]).assign(
        training=table.updates > 0, said=said, flag=said == "ml_training",
        p_training=detector.predict_proba_training(X))


def interval(part, column, draws=4000):
    """95% interval for a window share, resampling whole runs."""
    runs = part.groupby("run_id")[column].agg(["sum", "size"]).to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(runs), (draws, len(runs)))
    total = runs[pick].sum(axis=1)
    return np.quantile(total[:, 0] / total[:, 1], [.025, .975]).round(4).tolist()


def summarize(scored, threshold):
    scored = scored.assign(flag_1pct=scored.p_training > threshold)
    rows = []
    kinds = scored.collection.where(scored.attack.eq(""), scored.collection + ": " + scored.attack)
    for training in (True, False):
        side = scored[scored.training == training]
        parts = [("all", side), *side.groupby(kinds)]
        for name, part in parts:
            if len(part):
                row = dict(windows_are="training" if training else "not training", kind=name,
                           runs=part.run_id.nunique(), windows=len(part))
                for column in ("flag", "flag_1pct"):
                    row[column] = round(float(part[column].mean()), 4)
                    row[column + "_95ci"] = interval(part, column)
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partition", choices=("calibration", "test", "pilot"), required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--detector", type=pathlib.Path, help="folder of a frozen single-GPU detector")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    manifests = {p.parent: json.loads(p.read_text()) for p in sorted(RUNS.rglob("manifest.json"))}
    recordings = [NVML / folder.relative_to(RUNS).with_suffix(".parquet") for folder, m in manifests.items()
                  if m["partition"] == args.partition and m["sensors_on"]]
    missing = [p for p in recordings if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(recordings)} {args.partition} recordings missing, e.g. {missing[0]}")
    scored = score(recordings, args.workers, args.detector)
    args.out.mkdir(parents=True, exist_ok=True)
    rule = args.out / "threshold.json"
    if args.detector:
        rule = args.detector / "frozen.json"
    elif args.partition == "calibration":
        quiet = scored.loc[~scored.training, "p_training"]
        rule.write_text(json.dumps(dict(
            threshold=float(np.quantile(quiet, .99, method="higher")), flag_rule="p_training > threshold",
            set_on=f"{len(quiet)} calibration windows without training", target_false_alarms=0.01), indent=1) + "\n")
    threshold = json.loads(rule.read_text())["threshold"]
    name = args.partition + ("_retrained" if args.detector else "")
    scored.to_parquet(args.out / f"{name}.parquet", index=False)
    table = summarize(scored, threshold)
    table.to_csv(args.out / f"{name}_summary.csv", index=False)
    print(f"{len(recordings)} runs, {len(scored)} windows, threshold {threshold:.4f}, "
          f"AUC {roc_auc_score(scored.training, scored.p_training):.3f}")
    clean = scored[~scored.marker & ~scored.training]
    print(f"false alarms without calibration-marker windows: {clean.flag.mean():.4f} detector, "
          f"{(clean.p_training > threshold).mean():.4f} at threshold")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
