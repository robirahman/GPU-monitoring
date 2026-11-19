#!/usr/bin/env python3
"""The paper's headline, recomputed on the corrected original corpus.

What "corrected" means, precisely:
  * the paper's nine NVIDIA models (Table 1), H200 + H200 NVL merged;
    AMD and `unknown` dropped -- the paper never used them
  * runs that failed collection replaced by the re-run of the same cell on the
    same hardware (data/tier_a_recollections.json, 207 promotions)
  * `_mw8` re-runs folded back under the cell they stand in for
  * jobs with failed completion evidence excluded (data/quality_exclusions.json)
  * causal windows -- the within-run temporal leak fixed
  * job-level labels, as published (window labels are the appendix question)

Three holdout protocols, because they answer different questions:
  job_id    -- hold out whole physical executions          (main)
  run_id    -- hold out single streams, the paper's own    (main)
  workload  -- hold out whole workload families            (appendix)

    PYTHONPATH=. python3 scripts/paper_numbers.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifier.data_sources import restrict_to_paper_corpus  # noqa: E402
from classifier.threeway_improved import load_all_data, sliding_windows  # noqa: E402
from scripts.regen_headline import FOLDS, STRIDE, WINDOW, evaluate  # noqa: E402

OUT = PROJECT_ROOT / "docs/camera_ready_results_20261022/paper_numbers.json"
PROTOCOLS = [
    ("job_id", "main: hold out whole physical executions"),
    ("run_id", "main: hold out single streams (the paper's original protocol)"),
    ("workload", "appendix: hold out whole workload families"),
]


def provenance():
    def sha(p):
        f = PROJECT_ROOT / p
        return hashlib.sha256(f.read_bytes()).hexdigest() if f.is_file() else None

    promo = json.loads((PROJECT_ROOT / "data/tier_a_recollections.json").read_text())
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    return {
        "git_commit": commit,
        "quality_exclusions_sha256": sha("data/quality_exclusions.json"),
        "tier_a_recollections_sha256": sha("data/tier_a_recollections.json"),
        "promotions": len(promo.get("promoted", [])),
        "substitutions": sum(1 for e in promo.get("promoted", [])
                             if e.get("substitutes_cell")),
        "window_sec": WINDOW, "stride_sec": STRIDE, "folds": FOLDS,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main():
    t0 = time.time()
    print("loading tier A ...", flush=True)
    raw = load_all_data(tier="A_camera_ready")
    print(f"  [{time.time()-t0:.0f}s] {len(raw):,} rows, "
          f"{raw.run_id.nunique():,} run_ids", flush=True)

    paper = restrict_to_paper_corpus(raw)
    print(f"  paper corpus: {len(paper):,} rows, {paper.run_id.nunique():,} run_ids, "
          f"{paper.paper_gpu.nunique()} GPU classes, "
          f"{paper.workload_label.nunique():,} raw labels", flush=True)
    del raw

    print("building causal windows with job labels ...", flush=True)
    win = sliding_windows(paper, WINDOW, STRIDE,
                          run_level_mode="causal", work_events=None)
    print(f"  [{time.time()-t0:.0f}s] {len(win):,} windows", flush=True)

    results = []
    for key, why in PROTOCOLS:
        print(f"\nevaluating group_by={key} ({why}) ...", flush=True)
        r = evaluate(win, f"causal, job labels | holdout={key}", group_by=key)
        r["purpose"] = why
        results.append(r)
        if r.get("accuracy") is None:
            print(f"  NOT SCORED: {r.get('note')}", flush=True)
            continue
        print(f"  accuracy {r['accuracy']:.4f} +/- {r['std']:.4f} over {r['folds']} folds, "
              f"{r['groups']:,} groups", flush=True)
        print(f"  precision {r['precision']:.4f}  recall {r['recall']:.4f}  "
              f"specificity {r['specificity']:.4f}  FPR {r['false_positive_rate']:.4f}  "
              f"macro-F1 {r['macro_f1']:.4f}", flush=True)
        print(f"  jobs split across folds: {r['jobs_split_across_folds']}", flush=True)

    doc = {"corpus": "paper nine NVIDIA GPUs, corrected",
           "provenance": provenance(),
           "corpus_shape": {
               "windows": int(len(win)),
               "run_ids": int(win.run_id.nunique()),
               "job_ids": int(win.job_id.nunique()) if "job_id" in win else None,
               "gpu_classes": int(paper.paper_gpu.nunique()),
               "workloads": int(win.workload_label.map(
                   lambda s: str(s)).nunique()),
           },
           "results": results}
    OUT.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"\n[{time.time()-t0:.0f}s] wrote {OUT}")

    tab = pd.DataFrame([{k: r.get(k) for k in
                         ("group_by", "windows", "groups", "folds", "accuracy",
                          "std", "precision", "recall", "specificity", "macro_f1",
                          "jobs_split_across_folds")} for r in results])
    print("\n" + tab.to_string(index=False))


if __name__ == "__main__":
    main()
