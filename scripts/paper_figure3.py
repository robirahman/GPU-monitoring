#!/usr/bin/env python3
"""Figure 3 / Appendix D: accuracy against window size.

Published: 98.15% at 5s, 98.81% at 10s, and 98.2-99.0% flat from 15s onward.
Each window size is a separately built cache, scored with the headline's
estimator, folds and seed, so the only variable is the window.

    PYTHONPATH=. python3 scripts/paper_figure3.py --group-by run_id
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts.regen_headline import evaluate  # noqa: E402

CACHE = PROJECT_ROOT / "cache"
SIZES = [5, 10, 15, 30, 60, 120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-by", default="run_id",
                    choices=["run_id", "job_id", "workload"])
    ap.add_argument("--sizes", default=",".join(str(s) for s in SIZES))
    a = ap.parse_args()
    out = PROJECT_ROOT / f"docs/camera_ready_results_20261022/paper_figure3_{a.group_by}.json"

    rows = []
    for s in [int(x) for x in a.sizes.split(",")]:
        f = CACHE / f"win_{s}.parquet"
        if not f.is_file():
            print(f"  {s:4d}s  cache missing, skipping", flush=True)
            continue
        t0 = time.time()
        win = pd.read_parquet(f)
        r = evaluate(win, f"window={s}s", group_by=a.group_by)
        r["window_sec"] = s
        r["seconds"] = round(time.time() - t0, 1)
        rows.append(r)
        if r.get("accuracy") is None:
            print(f"  {s:4d}s  NOT SCORED: {r.get('note')}", flush=True)
        else:
            print(f"  {s:4d}s  n={r['windows']:7,}  acc {r['accuracy']:.4f} "
                  f"+/- {r['std']:.4f}  macro-F1 {r['macro_f1']:.4f}  "
                  f"[{r['seconds']:.0f}s]", flush=True)

    out.write_text(json.dumps({"figure": 3, "group_by": a.group_by,
                               "rows": rows}, indent=2) + "\n")
    print(f"\nwrote {out}")
    t = pd.DataFrame([{k: r.get(k) for k in
                       ("window_sec", "windows", "accuracy", "std", "macro_f1",
                        "precision", "recall", "specificity")} for r in rows])
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
