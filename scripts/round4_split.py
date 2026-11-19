#!/usr/bin/env python3
"""Table 5 with Round 4 split into single-GPU and multi-GPU, as the paper does.

No re-fitting: the per-family detection rates are already in paper_table57_*.json,
so this is a re-aggregation. Splitting by sub-round is a labelling choice, not a
measurement, and doing it this way keeps the numbers identical to the ones
already commented into the paper.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/srv/gpu-monitoring/cloudshell-workspace")
D = ROOT / "docs/camera_ready_results_20261022"

# Table 3/7 taxonomy: Round 4 covers composite+grad-accum on one GPU, and the
# DDP strategies across several. The paper reports these as separate rows.
MULTI_GPU = {"K_ddp", "K_ddp_accum", "L_ddp", "L_ddp_stagger"}
SINGLE_GPU_R4 = {"M_composite_memmin", "N_grad_accum", "O_composite_idle_pad"}

PUBLISHED = {
    "1": ("6-96%", "59-100%"), "2": ("0-91%", "80-100%"), "3": ("52-60%", "87-100%"),
    "4 (Single-GPU)": ("19-100%", "98-100%"), "4 (Multi-GPU)": ("72-100%", "100%"),
    "5": ("N/A", "43-87%"),
}


def label(fam, rnd):
    if rnd != 4:
        return str(int(rnd))
    if fam in MULTI_GPU:
        return "4 (Multi-GPU)"
    if fam in SINGLE_GPU_R4:
        return "4 (Single-GPU)"
    return "4 (unclassified)"


def rng(series):
    lo, hi = series.min() * 100, series.max() * 100
    return f"{lo:.1f}%" if abs(hi - lo) < 0.05 else f"{lo:.1f}-{hi:.1f}%"


for prot in ("run_id", "job_id"):
    f = D / f"paper_table57_{prot}.json"
    if not f.is_file():
        print(f"  {f.name} missing, skipping")
        continue
    df = pd.DataFrame(json.loads(f.read_text())["by_family"]).dropna(subset=["round"])
    df["row"] = [label(r.family, r.round) for r in df.itertuples()]
    unclassified = df[df.row.eq("4 (unclassified)")]
    if len(unclassified):
        print("  WARNING unclassified R4 families:", list(unclassified.family))

    out = []
    for row, g in df.groupby("row"):
        pub = PUBLISHED.get(row, ("?", "?"))
        out.append({
            "round": row, "families": len(g), "windows": int(g.windows.sum()),
            "published_baseline": pub[0], "baseline": rng(g.baseline),
            "published_unseen": pub[1], "hardened_unseen (LOO)": rng(g.loo),
            "hardened_in_dist": rng(g.hardened),
        })
    out.sort(key=lambda r: r["round"])
    print(f"\n=== TABLE 5, Round 4 split, holdout={prot} ===")
    print(pd.DataFrame(out).to_string(index=False))

    o = D / f"paper_table5_split_{prot}.json"
    o.write_text(json.dumps({"table": 5, "group_by": prot,
                             "round4_multi_gpu": sorted(MULTI_GPU),
                             "round4_single_gpu": sorted(SINGLE_GPU_R4),
                             "rows": out}, indent=2) + "\n")
    print(f"wrote {o}")
