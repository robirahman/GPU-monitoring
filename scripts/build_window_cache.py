#!/usr/bin/env python3
"""Cache the corrected paper corpus and its windows, once, for every later fit.

`sliding_windows` is single-threaded and the corpus load is ~30s, so doing
either inside each evaluation script wastes most of the wall clock. This writes

    cache/paper_corpus.parquet     the restricted, substituted telemetry
    cache/win_<sec>.parquet        windows at one size

The window frames are small (tens of MB against 21GB of raw telemetry), which
is what makes it cheap to ship them to worker VMs that never need the corpus.

    PYTHONPATH=. python3 scripts/build_window_cache.py --corpus
    PYTHONPATH=. python3 scripts/build_window_cache.py --window 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
CACHE = PROJECT_ROOT / "cache"
CORPUS = CACHE / "paper_corpus.parquet"


def corpus_frame(rebuild=False):
    import pandas as pd
    if CORPUS.is_file() and not rebuild:
        return pd.read_parquet(CORPUS)
    from classifier.data_sources import restrict_to_paper_corpus
    from classifier.threeway_improved import load_all_data
    t = time.time()
    raw = load_all_data(tier="A_camera_ready")
    paper = restrict_to_paper_corpus(raw)
    del raw
    CACHE.mkdir(exist_ok=True)
    paper.to_parquet(CORPUS, index=False)
    print(f"  [{time.time()-t:.0f}s] corpus cached: {len(paper):,} rows, "
          f"{paper.run_id.nunique():,} run_ids, {paper.paper_gpu.nunique()} GPU classes, "
          f"{paper.workload_label.nunique()} workloads -> {CORPUS}", flush=True)
    return paper


def build(window, stride):
    from classifier.threeway_improved import sliding_windows
    out = CACHE / f"win_{int(window)}.parquet"
    if out.is_file():
        print(f"  {out.name} exists, skipping", flush=True)
        return out
    paper = corpus_frame()
    t = time.time()
    win = sliding_windows(paper, float(window), float(stride),
                          run_level_mode="causal", work_events=None)
    # paper_gpu is per-run metadata; carry it onto each window for Table 4 / Figure 1.
    if "paper_gpu" not in win.columns:
        gmap = paper.drop_duplicates("run_id").set_index("run_id").paper_gpu
        win["paper_gpu"] = win.run_id.map(gmap)
    win.to_parquet(out, index=False)
    mb = out.stat().st_size / 1e6
    print(f"  [{time.time()-t:.0f}s] window={window}s stride={stride}s -> "
          f"{len(win):,} windows, {mb:.1f} MB, {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float)
    ap.add_argument("--stride", type=float)
    ap.add_argument("--corpus", action="store_true", help="build the corpus cache only")
    ap.add_argument("--rebuild", action="store_true")
    a = ap.parse_args()
    CACHE.mkdir(exist_ok=True)
    if a.corpus or a.window is None:
        corpus_frame(rebuild=a.rebuild)
        return
    build(a.window, a.stride if a.stride is not None else a.window / 2.0)


if __name__ == "__main__":
    main()
