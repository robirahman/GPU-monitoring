#!/usr/bin/env python3
"""Compare Trainium telemetry against GPU-monitoring runs from other vendors.

  python telemetry/compare_vendors.py --trainium outputs/telemetry \
      --others /path/to/GPU-monitoring/parquets --out outputs/telemetry/comparison

Writes <out>.md (report) and <out>_coverage.csv / <out>_signals.csv.

Two questions:
  1. Coverage -- how many telemetry channels each platform exposes at 1 Hz, and which
     of the 20 shared-schema columns are actually live (not -1 / NaN / constant).
  2. Signals  -- for training runs, the shared signals side by side (utilisation,
     memory, power) plus the temporal features the classifier's Stage 2 relies on.
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

SHARED = ["gpu_utilization_pct", "mem_utilization_pct", "mem_used_mb", "mem_total_mb",
          "power_draw_w", "temperature_c", "sm_clock_mhz", "mem_clock_mhz",
          "pcie_tx_mbps", "pcie_rx_mbps", "encoder_util_pct", "decoder_util_pct",
          "fan_speed_pct"]
NON_SIGNAL = {"timestamp_epoch", "gpu_index", "mem_total_mb", "host_mem_total_mb",
              "worker_id", "chip_index"}
# Public board-power specs, used only to put watts on a % scale next to Trainium's
# "% of peak" reading. Approximate; the two are not identical quantities.
TDP_W = {"NVIDIA H200 NVL": 600, "NVIDIA GeForce RTX 5090": 575, "NVIDIA H100 80GB HBM3": 700,
         "NVIDIA A100-SXM4-40GB": 400, "NVIDIA B200": 1000, "AMD Instinct MI300X VF": 750,
         "AMD Radeon RX 9070 XT": 304}


def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) >= 1e5 else f"{v:.2f}"
        return str(v)
    rows = [list(df.columns)] + [[fmt(v) for v in r] for r in df.itertuples(index=False)]
    lines = ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    lines.insert(1, "|" + "---|" * len(df.columns))
    return "\n".join(lines)


def is_live(s: pd.Series) -> bool:
    s = pd.to_numeric(s, errors="coerce").replace(-1, np.nan).dropna()
    return len(s) > 1 and s.nunique() > 1


def metric_kind(col: str) -> str:
    """Collapse per-instance indices (rank, core, die, CPU, loaded graph, list
    position) so N copies of one metric count once. Leaves fp16/p99 etc. alone."""
    col = re.sub(r"(rt|nc|die|sg)\d+", r"\1N", col)
    col = re.sub(r"nc_v3\.\d+", "nc_v3.N", col)
    col = re.sub(r"_\d+(?=_|$)", "_N", col)
    return col


def acf1(x: pd.Series) -> float:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return float(x.autocorr(1)) if len(x) > 3 and x.std() > 0 else float("nan")


def summarize(path: str) -> tuple[dict, dict]:
    d = pd.read_parquet(path)
    hw = str(d["gpu_name"].iloc[0]) if "gpu_name" in d else "?"
    label = str(d["workload_label"].iloc[0]) if "workload_label" in d else os.path.basename(path)
    num = d.select_dtypes("number")
    signals = [c for c in num.columns if c not in NON_SIGNAL]
    live = [c for c in signals if is_live(num[c]) and not c.endswith("_period")]
    cov = {
        "hardware": hw, "workload": label, "samples": len(d),
        "numeric_channels": len(signals), "live_channels": len(live),
        "live_kinds": len({metric_kind(c) for c in live}),
        "shared_live": sum(c in live for c in SHARED if c != "mem_total_mb"),
        "shared_live_cols": ",".join(c for c in SHARED if c in live),
        "native_live": sum(not c.startswith(tuple(SHARED)) for c in live),
    }
    util = pd.to_numeric(d.get("gpu_utilization_pct"), errors="coerce")
    active = util > 5
    a = d[active] if active.sum() > 10 else d
    if "neuron_power_util_pct" in d:
        pwr, pwr_kind = a["neuron_power_util_pct"], "% of peak (driver)"
    elif hw in TDP_W and "power_draw_w" in d:
        pwr, pwr_kind = 100 * a["power_draw_w"] / TDP_W[hw], f"% of {TDP_W[hw]} W TDP"
    else:
        pwr, pwr_kind = pd.Series(dtype=float), "n/a"
    au = pd.to_numeric(a["gpu_utilization_pct"], errors="coerce")
    mem = pd.to_numeric(a["mem_used_mb"], errors="coerce") / pd.to_numeric(a["mem_total_mb"], errors="coerce")
    sig = {
        "hardware": hw, "workload": label, "samples_used": int(len(a)), "active_only": bool(active.sum() > 10),
        "util_mean": au.mean(), "util_std": au.std(), "util_acf1": acf1(au),
        "mem_frac_mean": 100 * mem.mean(),
        "power_pct_mean": pwr.mean(), "power_pct_std": pwr.std(), "power_acf1": acf1(pwr),
        "power_scale": pwr_kind,
    }
    return cov, sig


NATIVE = {
    "cores busy": "nmon_cores_in_use",
    "core util % (busy cores)": None,
    "power % peak": "neuron_power_util_pct",
    "power std": None,
    "HW FLOP/s (driver)": "neuron_flops_per_s",
    "effective FLOP/s (monitor)": "nmon_effective_flops_total",
    "graph execs/s": "neuron_exec_per_s",
    "device latency p50 ms": "nmon_latency_device_p50_s",
    "device latency p99 ms": "nmon_latency_device_p99_s",
    "HBM tensors MB": "neuron_mem_tensors_mb",
    "HBM model code MB": "neuron_mem_model_code_mb",
    "loaded graphs (max/rank)": None,
    "throttle mean %": "neuron_ham_throttle_mean_pct",
    "host CPU %": "host_cpu_util_pct",
}


def trainium_native(files) -> pd.DataFrame:
    out = []
    for f in files:
        d = pd.read_parquet(f)
        if d.get("vendor", pd.Series(["?"])).iloc[0] != "AWS":
            continue
        a = d[d["gpu_utilization_pct"] > 5]
        a = a if len(a) > 10 else d
        r = {"workload": d["workload_label"].iloc[0], "samples": len(a)}
        for name, col in NATIVE.items():
            if col is None:
                continue
            v = pd.to_numeric(a.get(col), errors="coerce").median() if col in a else float("nan")
            r[name] = v * 1e3 if col.endswith("_s") and "latency" in col else v
        busy = r["cores busy"]
        n_logical = sum(bool(re.fullmatch(r"nmon_nc\d+_neuroncore_utilization", c)) for c in d.columns) or 1
        r["core util % (busy cores)"] = a["gpu_utilization_pct"].median() * n_logical / busy if busy else 0.0
        r["power std"] = a["neuron_power_util_pct"].std()
        ids = [c for c in a.columns if re.fullmatch(r"nmon_raw_rt\d+_memory_used_loaded_models_\d+_model_id", c)]
        per_rank = {}
        for c in ids:
            rk = c.split("_")[2]
            per_rank[rk] = per_rank.get(rk, 0) + a[c].notna()
        r["loaded graphs (max/rank)"] = max((v.median() for v in per_rank.values()), default=0)
        out.append({k: r.get(k) for k in ["workload", "samples", *NATIVE]})
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trainium", default="outputs/telemetry")
    ap.add_argument("--others", required=True)
    ap.add_argument("--out", default="outputs/telemetry/comparison")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.trainium, "*.parquet"))) + \
            sorted(glob.glob(os.path.join(args.others, "*.parquet")))
    covs, sigs = zip(*(summarize(f) for f in files))
    cov, sig = pd.DataFrame(covs), pd.DataFrame(sigs)
    cov.to_csv(f"{args.out}_coverage.csv", index=False)
    sig.to_csv(f"{args.out}_signals.csv", index=False)

    with open(f"{args.out}.md", "w") as f:
        f.write("# Trainium vs other accelerators: telemetry comparison\n\n")
        f.write("## 1. Coverage (1 Hz, always-on sources)\n\n")
        f.write("`live` = numeric, varies during the run, not the -1 sentinel. `live_kinds` collapses "
                "per-rank/core/die/CPU/graph copies of one metric into one. "
                "`shared_live` counts the 12 shared-schema signal columns.\n\n")
        f.write(md_table(cov.drop(columns=["shared_live_cols"])) + "\n\n")
        f.write("Live shared-schema columns per platform:\n\n")
        for hw, g in cov.groupby("hardware", sort=False):
            cols = sorted({c for v in g.shared_live_cols for c in v.split(",") if c},
                          key=SHARED.index)
            f.write(f"- **{hw}** ({len(cols)}/12): {', '.join(cols) or '(none)'}\n")
        f.write("\n## 2. Shared signals (active samples, util > 5%, when the run has > 10 of them; else whole run)\n\n")
        f.write(md_table(sig) + "\n")
        f.write("\n## 3. Trainium-native signals by workload (median over active samples)\n\n")
        f.write(md_table(trainium_native(files)) + "\n")
    print(open(f"{args.out}.md").read())


if __name__ == "__main__":
    main()
