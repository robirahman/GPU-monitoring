#!/usr/bin/env python3
"""Make training_windows.parquet, the table fit.py learns from.

    UNSEEN_WORK=<folder> python detectors/single_gpu_2026-12-31/build.py

Two sources, both 30 s windows every 15 s from one GPU at a time:
  older   NVIDIA windows from docs/unseen_workloads_2026-12-26/scripts
          (build_rest_raw, build_stream, prep_transfer), at most 24 per job
  h200    calibration and pilot runs of the H200 campaign, never the test runs
Every row lists the programs that were running, so whole programs can be held out.
"""
import gzip
import json
import os
import pathlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from classifier.model_store import load
from h200_campaign.score_nvml import NVML, RUNS, windows_of

# Missing from the older table, or dependent on when the recording was started.
DROP = re.compile("dcgm_|encoder_|decoder_|first_30s|time_to_mem_plateau")
RESERVED = re.compile("efficientnet|effnet|olmo|pythia|bark|openmm|rapids|cudf|(?<![a-z])dit(?![a-z])", re.I)
# Which older workloads use the same model or program as an H200 calibration run.
# The older evasion programs train ResNet unless their name says otherwise.
SAME = {
    "bert": "bert",
    "resnet": "resnet|_rn50|^pytorch_training|^adversarial_(?!llmc|mm)|^dilution_sweep|^training_|^batch_size|"
              "^width_sweep|^baseline|^ec\\d|ddpstagger|^inference$|^ddp_",
    "mlp": "mlp",
    "qwen": "qwen|deepseek_r1|^whitebox|bestofn|ppo_rlhf|llmc|modern_inference|^adversarial_mm|train_lora",
    "phi3": "phi3",
    "whisper": "whisper",
    "cufft": "fft",
    "render": "render|blender",
    "nbody": "nbody",
}


def older(columns):
    w = pd.read_parquet(os.environ["UNSEEN_WORK"] + "/work/transfer_windows.parquet")
    w = w[w.vendor == "NVIDIA"]
    name = w.workload_label.str.lower().str.replace(r"^(?:smoke_)?s\d+_", "", regex=True)
    held = [";".join(p for p, rule in SAME.items() if re.search(rule, n) or re.search(rule, f))
            for n, f in zip(name, w.family)]
    return w[columns].assign(source="older", run_id=w.job_id, window_start=w.window_start, gpu_name=w.gpu_name,
                             kind=w.workload_label, group=w.family, programs=held,
                             truth=w.threeway_label, fit=True)


def h200_run(recording):
    folder = RUNS / recording.relative_to(NVML).with_suffix("")
    manifest = json.loads((folder / "manifest.json").read_text())
    w = windows_of(recording)
    start, end = w.window_start.to_numpy(), w.window_end.to_numpy()
    kind, attack = manifest["kind"], (manifest.get("attack") or {}).get("strategy", "")
    slots = []                                              # (program, serves?, start, end)
    if kind == "timeline":
        begun = {}
        with gzip.open(folder / "events.jsonl.gz", "rt") as f:
            for line in f:
                if "segment_proc_" not in line:
                    continue
                e = json.loads(line)
                x = e["extra"]
                if e["event"] == "segment_proc_launch":
                    begun[x["seg"], x["proc"]] = (x["label"], x["kind"] == "serve", e["wall_ns"] / 1e9)
                elif e["event"] == "segment_proc_exit":
                    slots.append((*begun.pop((x["seg"], x["proc"])), e["wall_ns"] / 1e9))
    else:
        names = manifest["family"].split("+")
        serves = {"phi3", "whisper", "wav2vec2"}
        if attack == "interleaving" or manifest.get("collection_type") == "attack_cover_only_control":
            names = sorted({*names, "cufft"})
        slots = [(n, n in serves, -np.inf, np.inf) for n in names]
    programs, truth = [], []
    for s, e, training in zip(start, end, w.training_seconds > 0):
        on = [x for x in slots if x[2] < e and x[3] > s]
        programs.append(";".join(sorted({x[0] for x in on})) or "idle")
        truth.append("ml_training" if training else "ml_inference" if any(x[1] for x in on) else "other")
    out = w.assign(source="h200", gpu_name="NVIDIA H200 NVL", kind=w.collection.where(w.attack.eq(""), "attack: " + w.attack),
                   programs=programs, truth=truth,
                   group=["h200_" + ("train_" * (t == "ml_training") + p if ";" not in p or t == "ml_training"
                                     else "overlap") for p, t in zip(programs, truth)])
    order, size = np.arange(len(out)), len(out)
    out["fit"] = (order * 24 // size) != ((order - 1) * 24 // size)      # at most 24 evenly spaced windows per run
    return out


def main():
    columns = [c for c in load()[1]["feature_cols"] if not DROP.search(c)]
    runs = {p.parent: json.loads(p.read_text()) for p in sorted(RUNS.rglob("manifest.json"))}
    files = [NVML / f.relative_to(RUNS).with_suffix(".parquet") for f, m in runs.items()
             if m["partition"] in ("calibration", "pilot") and m["sensors_on"]]
    with ProcessPoolExecutor(4) as pool:
        new = pd.concat(pool.map(h200_run, files), ignore_index=True)
    keep = [*columns, "source", "run_id", "window_start", "gpu_name", "kind", "group", "programs", "truth", "fit"]
    old = older(columns)
    table = pd.concat([old[keep], new[keep]], ignore_index=True)
    names = table.group + " " + table.programs + " " + table.kind
    if names.str.contains(RESERVED).any():
        raise SystemExit("a reserved test program is in the training table")
    table[columns] = table[columns].replace([np.inf, -np.inf], np.nan).astype("float32")
    table.to_parquet(HERE / "training_windows.parquet", index=False, compression="zstd")
    print(table.groupby(["source", "truth"]).agg(windows=("fit", "size"), fitted=("fit", "sum"),
                                                 runs=("run_id", "nunique"), groups=("group", "nunique")))
    print(len(columns), "features")


if __name__ == "__main__":
    main()
