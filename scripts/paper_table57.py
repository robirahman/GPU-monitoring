#!/usr/bin/env python3
"""Tables 5 and 7: adversarial detection by evasion family and by round.

Every adversarial workload is disguised TRAINING, so "detection rate" is recall
on that family's training-labelled windows. Three conditions, matching the
published columns:

  baseline  train on CLEAN (non-adversarial) windows only, test on the family.
            What a detector that has never seen evasion does.
  loo       train on everything EXCEPT this family, test on the family.
            Does hardening against other attacks generalise to an unseen one?
            This is the paper's "hardened, unseen" column and the honest number.
  hardened  train on everything INCLUDING this family (grouped CV so a run is
            not in both folds). In-distribution; reported as a sanity check,
            not a generalisation claim.

    PYTHONPATH=. python3 scripts/paper_table57.py --group-by run_id
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from classifier.threeway_improved import get_feature_cols  # noqa: E402
from classifier.workload_labels import canonical_workload  # noqa: E402
from scripts.regen_headline import FOLDS  # noqa: E402

CACHE = PROJECT_ROOT / "cache"

# The paper's own taxonomy (Table 7), used only to group families into rounds.
ROUND_OF = {
    "A_util_modulation": 1, "B_low_util": 1, "D_temporal_disruption": 1,
    "E_memory_minimal": 2, "F_interleave": 2, "G_clock_throttled": 2,
    "H_mimicry": 2, "I_stochastic": 2, "J_pid": 2,
    "K_online_learning": 3, "L_diluted": 3,
    "M_composite_memmin": 4, "N_grad_accum": 4, "O_composite_idle_pad": 4,
    "K_ddp": 4, "K_ddp_accum": 4, "L_ddp": 4, "L_ddp_stagger": 4,
    "whitebox_full": 5, "whitebox_lora": 5,
}


def family_of(label):
    """Evasion family for an adversarial label, or None if the workload is clean."""
    s = canonical_workload(str(label))
    m = re.match(r"^adversarial_([A-Z]_[a-z_]+?)(?:_\d+)*$", s)
    if m:
        base = m.group(1)
        for known in sorted(ROUND_OF, key=len, reverse=True):
            if base == known or base.startswith(known):
                return known
        return base
    if s.startswith("whitebox"):
        return "whitebox_lora" if "lora" in s else "whitebox_full"
    if s.startswith("adversarial_composite"):
        return "O_composite_idle_pad"
    if s.startswith("adversarial_"):
        return re.sub(r"^adversarial_", "", s)
    return None


def forest():
    return RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                  random_state=42, n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=30.0)
    ap.add_argument("--group-by", default="run_id",
                    choices=["run_id", "job_id", "workload"])
    a = ap.parse_args()
    out = PROJECT_ROOT / f"docs/camera_ready_results_20261022/paper_table57_{a.group_by}.json"

    win = pd.read_parquet(CACHE / f"win_{int(a.window)}.parquet")
    win["family"] = win.workload_label.map(family_of)
    feats = get_feature_cols(win)
    X = win[feats].astype(float).fillna(0.0).to_numpy(np.float32)
    y = (win.threeway_label == "ml_training").to_numpy(int)
    fam = win.family.to_numpy(object)
    clean = pd.isna(win.family).to_numpy()
    print(f"{len(win):,} windows | clean {clean.sum():,} | "
          f"adversarial {(~clean).sum():,} | families {win.family.nunique()}",
          flush=True)

    # One baseline fit, reused for every family.
    t0 = time.time()
    base_clf = forest().fit(X[clean], y[clean])
    print(f"  baseline (clean-only) fitted on {clean.sum():,} windows "
          f"[{time.time()-t0:.0f}s]", flush=True)

    # One hardened CV pass over everything, out-of-fold predictions reused.
    g = win[a.group_by].astype(str).to_numpy()
    n = min(FOLDS, len(np.unique(g)))
    oof = np.full(len(y), -1, dtype=int)
    for tr, te in StratifiedGroupKFold(n_splits=n, shuffle=True,
                                       random_state=42).split(X, y, g):
        oof[te] = forest().fit(X[tr], y[tr]).predict(X[te])
    print(f"  hardened out-of-fold pass done [{time.time()-t0:.0f}s]", flush=True)

    rows = []
    for family in sorted(f for f in win.family.dropna().unique()):
        m = (fam == family) & (y == 1)          # disguised training windows only
        if not m.sum():
            continue
        # Train on everything else: clean windows plus every other family.
        loo_tr = fam != family
        clf = forest().fit(X[loo_tr], y[loo_tr])
        rows.append({
            "family": family, "round": ROUND_OF.get(family),
            "windows": int(m.sum()),
            "variants": int(win.loc[m, "workload_label"].nunique()),
            "baseline": float((base_clf.predict(X[m]) == 1).mean()),
            "loo": float((clf.predict(X[m]) == 1).mean()),
            "hardened": float((oof[m] == 1).mean()),
        })
        r = rows[-1]
        print(f"  {family:24s} R{r['round']}  n={r['windows']:6,} v={r['variants']:2d}  "
              f"baseline {r['baseline']*100:6.1f}%  LOO {r['loo']*100:6.1f}%  "
              f"hardened {r['hardened']*100:6.1f}%  [{time.time()-t0:.0f}s]", flush=True)

    df = pd.DataFrame(rows)
    by_round = []
    for rd, g2 in df.dropna(subset=["round"]).groupby("round"):
        by_round.append({
            "round": int(rd), "families": int(len(g2)),
            "windows": int(g2.windows.sum()),
            "baseline_min": float(g2.baseline.min()), "baseline_max": float(g2.baseline.max()),
            "loo_min": float(g2.loo.min()), "loo_max": float(g2.loo.max()),
            "hardened_min": float(g2.hardened.min()), "hardened_max": float(g2.hardened.max()),
        })

    out.write_text(json.dumps({"tables": [5, 7], "window_sec": a.window,
                               "group_by": a.group_by,
                               "by_family": rows, "by_round": by_round}, indent=2) + "\n")
    print(f"\nwrote {out}")
    print("\n=== Table 7: by family ===")
    print(df.to_string(index=False))
    print("\n=== Table 5: by round (min-max across families) ===")
    print(pd.DataFrame(by_round).to_string(index=False))


if __name__ == "__main__":
    main()
