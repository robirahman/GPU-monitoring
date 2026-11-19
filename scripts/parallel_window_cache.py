#!/usr/bin/env python3
"""Build a window cache in parallel by sharding on run_id.

`sliding_windows` groups by (run_id, gpu_uuid, hostname, workload_label) and
every run-level feature is computed from that run's own rows, so runs are
independent and the work shards cleanly. Serially this is the long pole:
window count scales as 1/stride, and a 5s/2.5s cache is ~195k windows, over
three hours single-threaded. Sharded across 32 cores it is minutes.

Correctness note: sharding must be by run_id, never by row. Splitting a run
across shards would compute its run-level features from a fragment.

    PYTHONPATH=. python3 scripts/parallel_window_cache.py --window 5 --jobs 32
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
CACHE = PROJECT_ROOT / "cache"
CORPUS = CACHE / "paper_corpus.parquet"

_SHARD = {}


def _init(path, window, stride, mode='causal'):
    _SHARD["frame"] = pd.read_parquet(path)
    _SHARD["window"] = window
    _SHARD["stride"] = stride
    _SHARD["mode"] = mode


def _work(run_ids):
    from classifier.threeway_improved import sliding_windows
    df = _SHARD["frame"]
    sub = df[df.run_id.isin(set(run_ids))]
    if sub.empty:
        return None
    w = sliding_windows(sub, _SHARD["window"], _SHARD["stride"],
                        run_level_mode=_SHARD["mode"], work_events=None)
    return w if len(w) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, required=True)
    ap.add_argument("--stride", type=float)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out")
    ap.add_argument("--corpus", help="explicit corpus parquet")
    ap.add_argument("--mode", default="causal", choices=["causal", "orig"],
                    help="orig reproduces the published within-run temporal leak")
    a = ap.parse_args()
    stride = a.stride if a.stride is not None else a.window / 2.0
    suffix = "" if a.mode == "causal" else f"_{a.mode}"
    out = Path(a.out) if a.out else CACHE / f"win_{int(a.window)}{suffix}.parquet"

    t0 = time.time()
    src = Path(a.corpus) if a.corpus else CORPUS
    corpus = pd.read_parquet(src)
    runs = pd.unique(corpus.run_id)
    # Balance shards by row count, not run count: runs differ by orders of
    # magnitude in length and a naive split leaves one worker holding the tail.
    size = corpus.groupby("run_id").size().sort_values(ascending=False)
    buckets = [[] for _ in range(a.jobs)]
    load = np.zeros(a.jobs, dtype=np.int64)
    for rid, n in size.items():
        i = int(np.argmin(load))
        buckets[i].append(rid)
        load[i] += n
    buckets = [b for b in buckets if b]
    print(f"{len(corpus):,} rows, {len(runs):,} runs -> {len(buckets)} shards "
          f"(rows/shard min {load[load>0].min():,} max {load.max():,})", flush=True)

    parts = []
    with ProcessPoolExecutor(max_workers=len(buckets), initializer=_init,
                             initargs=(str(src), a.window, stride, a.mode)) as ex:
        for i, w in enumerate(ex.map(_work, buckets), 1):
            if w is not None:
                parts.append(w)
            if i % 8 == 0 or i == len(buckets):
                done = sum(len(p) for p in parts)
                print(f"  [{time.time()-t0:5.0f}s] {i}/{len(buckets)} shards, "
                      f"{done:,} windows", flush=True)

    win = pd.concat(parts, ignore_index=True)
    gmap = corpus.drop_duplicates("run_id").set_index("run_id").paper_gpu
    if "paper_gpu" not in win.columns:
        win["paper_gpu"] = win.run_id.map(gmap)
    out.parent.mkdir(exist_ok=True)
    win.to_parquet(out, index=False)
    print(f"[{time.time()-t0:.0f}s] mode={a.mode} window={a.window}s stride={stride}s -> "
          f"{len(win):,} windows, {out.stat().st_size/1e6:.1f} MB, {out}", flush=True)


if __name__ == "__main__":
    main()
