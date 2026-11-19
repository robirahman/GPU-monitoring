#!/usr/bin/env python3
"""Tables 1 and 2: the corpus itself, on the corrected nine-model corpus.

Table 1 is instances by GPU type. Table 2 is workloads and runs per category;
published as 93 training / 40 inference / 16 other workloads and 867 / 352 /
185 runs, with prose claiming 162 distinct workloads against a table summing
to 149 -- a discrepancy that predates this work.
"""
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from classifier.data_sources import paper_gpu_class  # noqa: E402

CACHE = PROJECT_ROOT / "cache"
OUT = PROJECT_ROOT / "docs/camera_ready_results_20261022/paper_table12.json"
PUB2 = {"ml_training": (93, 867), "ml_inference": (40, 352), "other": (16, 185)}

corpus = pd.read_parquet(CACHE / "paper_corpus.parquet")
win = pd.read_parquet(CACHE / "win_30.parquet")

print(f"corpus: {len(corpus):,} rows, {corpus.run_id.nunique():,} run_ids, "
      f"{corpus.workload_label.nunique()} workloads, "
      f"{corpus.paper_gpu.nunique()} GPU classes")

print("\n=== TABLE 1: by GPU class ===")
t1 = (corpus.groupby("paper_gpu")
      .agg(run_ids=("run_id", "nunique"),
           workloads=("workload_label", "nunique"),
           rows=("run_id", "size"))
      .reset_index().sort_values("paper_gpu"))
print(t1.to_string(index=False))

print("\n=== TABLE 2: workloads and runs per category ===")
lab = win.drop_duplicates(["workload_label", "run_id"])[
    ["workload_label", "run_id", "threeway_label"]]
rows = []
for cat in ("ml_training", "ml_inference", "other"):
    g = lab[lab.threeway_label == cat]
    pw, pr = PUB2[cat]
    rows.append({"category": cat,
                 "published_workloads": pw, "workloads": int(g.workload_label.nunique()),
                 "published_runs": pr, "runs": int(g.run_id.nunique())})
t2 = pd.DataFrame(rows)
print(t2.to_string(index=False))
print(f"\n  workload total: published table {sum(v[0] for v in PUB2.values())} "
      f"(prose says 162) | regenerated {int(t2.workloads.sum())}")
print(f"  run total     : published {sum(v[1] for v in PUB2.values())} "
      f"(prose says 1,404) | regenerated {int(t2.runs.sum())}")

from classifier.threeway_improved import get_feature_cols  # noqa: E402
feats = get_feature_cols(win)
print(f"\n=== APPENDIX A.3: features per window ===")
print(f"  published 166 | regenerated {len(feats)}")

OUT.write_text(json.dumps({"tables": [1, 2],
                           "table1": t1.to_dict("records"),
                           "table2": t2.to_dict("records"),
                           "n_features": len(feats),
                           "published_n_features": 166}, indent=2) + "\n")
print(f"\nwrote {OUT}")
