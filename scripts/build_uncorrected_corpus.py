#!/usr/bin/env python3
"""The corpus as published: no promotions, no quality exclusions.

Isolates "did correcting the DATA change cross-GPU transfer?" from "did
correcting the CODE change it?". Everything else is held fixed: same nine GPU
classes, same causal windowing, same estimator and seed.

Two things are undone relative to the corrected corpus:
  * the 207 promoted re-collections are dropped (identified by run_id from
    data/tier_a_recollections.json), leaving the originally-collected streams
  * apply_quality_exclusions is neutralised, so the 92 jobs with failed
    completion evidence stay in, as they were when the paper was written

The exclusion bypass still assigns stream_id/job_id, because downstream code
needs those columns; it simply drops nothing.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/srv/gpu-monitoring/cloudshell-workspace")
sys.path.insert(0, str(ROOT))

import classifier.data_sources as ds  # noqa: E402

_real = ds.apply_quality_exclusions


def _no_exclusions(frame, root=ds.ROOT):
    from classifier.multinode_features import assign_stream_and_job_ids
    out = assign_stream_and_job_ids(frame)
    out.reset_index(drop=True, inplace=True)
    print(f"  [exclusions bypassed] kept all {len(out):,} rows", flush=True)
    return out


ds.apply_quality_exclusions = _no_exclusions
import classifier.threeway_improved as ti  # noqa: E402
ti.apply_quality_exclusions = _no_exclusions

from classifier.data_sources import restrict_to_paper_corpus  # noqa: E402

OUT = ROOT / "cache/paper_corpus_uncorrected.parquet"

promoted = {e["run_id"] for e in json.loads(
    (ROOT / "data/tier_a_recollections.json").read_text()).get("promoted", [])}
print(f"promotions to remove: {len(promoted)} run_ids")

raw = ti.load_all_data(tier="A_camera_ready")
print(f"tier A (with promotions, no exclusions): {len(raw):,} rows, "
      f"{raw.run_id.nunique():,} run_ids")

pre = raw[~raw.run_id.astype(str).isin(promoted)]
print(f"after dropping promotions           : {len(pre):,} rows, "
      f"{pre.run_id.nunique():,} run_ids")

paper = restrict_to_paper_corpus(pre, substitute=False)
print(f"restricted to the nine GPU classes  : {len(paper):,} rows, "
      f"{paper.run_id.nunique():,} run_ids, {paper.paper_gpu.nunique()} classes, "
      f"{paper.workload_label.nunique()} workloads")

paper.to_parquet(OUT, index=False)
print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB)")
