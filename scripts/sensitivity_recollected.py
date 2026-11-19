#!/usr/bin/env python3
"""Tier A's numbers if the unusable jobs had been collected properly.

Three configurations, each scored the same way:

  tier A as collected          the real figure
  + B200/H200                  the two devices re-collected 2026-10-28/29
  + every re-collection        those plus A100 (2026-10-23/26) and the
                               RTX 4050 laptop (2026-10-27)

None of these is tier A's number. The re-collected runs are months later and
some came through software paths that did not exist when the corpus was
frozen; the starved cells are collected under `_mw8` labels because re-running
the originals reproduces the starvation, so they ADD a workload rather than
substituting for one. The archived jobs they answer for are already excluded
by data/quality_exclusions.json, so the net effect is those cells going from
absent to present.

    PYTHONPATH=. python3 scripts/sensitivity_recollected.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifier.threeway_improved import load_all_data, sliding_windows  # noqa: E402
from scripts.regen_headline import STRIDE, WINDOW, evaluate  # noqa: E402

DATA = PROJECT_ROOT / "data"
MANIFEST = PROJECT_ROOT / "docs/camera_ready_manifest_20261022/streams.parquet"
RECOLLECT = PROJECT_ROOT / "docs/camera_ready_results_20261022/recollection_list.csv"


def recollected_files():
    """Post-freeze streams of the (cell, device) pairs tier A failed to collect.

    Derived rather than globbed: the previous hand-written patterns looked in
    data/ root only and carried a fixed stamp, so they missed the A100
    re-collections under data/gcp/<stamp>/ and everything collected after the
    patterns were written.
    """
    man = pd.read_parquet(MANIFEST)
    broken = pd.read_csv(RECOLLECT)
    # a starved cell is re-collected under its worker-fed name
    want = set()
    for cell, hw in zip(broken.cell, broken.hw):
        want.add((cell, hw))
        want.add((cell + "_mw8", hw))
    # C_followup only. B_rebuttal is the July rebuttal era, a different body of
    # work that happens to share some cell names; folding it in here would
    # label it a re-collection of something it never re-collected.
    later = man[man.tier.eq("C_followup")]
    hit = later[[(b, h) in want for b, h in zip(later.base, later.hw)]]
    return sorted({str(PROJECT_ROOT / f) for f in hit.file})


RECOLLECTED = recollected_files()


CONFIGS = [
    ("tier A as collected", None),
    ("+ every re-collection", RECOLLECTED),
]


def run(tag, extra):
    raw = load_all_data(tier="A_camera_ready", extra_files=extra)
    print(f"\n{tag}: {len(raw):,} rows, {raw.run_id.nunique():,} runs", flush=True)
    out = []
    for name, mode, events in (("published (leaky, job labels)", "orig", None),
                               ("causal, job labels", "causal", None),
                               ("causal, window labels", "causal", "auto")):
        win = sliding_windows(raw, WINDOW, STRIDE, run_level_mode=mode, work_events=events)
        res = evaluate(win, name)
        res["config"] = tag
        out.append(res)
        print(f"  {name}: {res.get('windows')} windows, acc={res.get('accuracy')}",
              flush=True)
        if events == "auto":
            res2 = evaluate(win, "causal, window labels, steps-only", steps_only=True)
            res2["config"] = tag
            out.append(res2)
            print(f"  steps-only: {res2.get('windows')} windows, "
                  f"acc={res2.get('accuracy')}", flush=True)
    return out


def main() -> int:
    print(f"re-collected streams folded in: {len(RECOLLECTED)}")
    rows = []
    for tag, extra in CONFIGS:
        rows += run(tag, extra)
    df = pd.DataFrame(rows)
    cols = ["config", "variant", "windows", "workloads", "accuracy", "std", "training_share"]
    print("\n" + df[[c for c in cols if c in df]].to_string(index=False))
    out = PROJECT_ROOT / "docs/camera_ready_results_20261022/sensitivity_recollected.csv"
    df.to_csv(out, index=False)
    print(f"\nwrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
