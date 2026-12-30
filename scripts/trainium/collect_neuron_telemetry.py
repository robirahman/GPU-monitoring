#!/usr/bin/env python3
"""AWS Trainium (Neuron) telemetry collector -- GPU-monitoring-schema-compatible.

Writes one parquet per run with the SAME 20 shared column names as the NVML / AMD-SMI /
TPU collectors in github.com/robirahman/GPU-monitoring (scripts/collect_telemetry.py),
so the classifier ingests it unchanged, plus Neuron-native `neuron_*` / `nmon_*` columns.

Sources (both always-on, no profiler, no workload instrumentation):
  1. Neuron driver sysfs  /sys/devices/virtual/neuron_device/neuron<N>/...
     (per-physical-core tensor-engine cycle counters, power utilisation per die,
     throttle, per-category HBM usage, FLOP / exec / error counters, ECC)
  2. neuron-monitor (JSON stream, 1 s period): per-logical-core utilisation and
     FLOPs, execution counts + latency percentiles, runtime memory, runtime vCPU.

Column contract (shared schema; -1 = never exposed on Trainium, as in the TPU port):
  gpu_utilization_pct  <- neuron-monitor neuroncore_utilization, mean over ALL logical
                          cores of the device (0.0 when no runtime is attached)
  mem_used_mb          <- sum of driver device_mem/present over cores
  mem_total_mb         <- device HBM capacity
  sm_clock_mhz, mem_utilization_pct, power_draw_w, temperature_c, mem_clock_mhz, pcie_tx_mbps,
  pcie_rx_mbps, encoder_util_pct, decoder_util_pct, fan_speed_pct = -1
  (power IS exposed, but only as % of peak -> neuron_power_util_pct, not watts)

Usage:
  # wrap a workload (telemetry runs for the lifetime of the command, log captured)
  python telemetry/collect_neuron_telemetry.py --label smolvlm2_vqa_train -- ./01_train.sh
  # fixed-duration capture (e.g. idle baseline)
  python telemetry/collect_neuron_telemetry.py --label idle --duration 60
"""

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.parquet as pq

UNAVAILABLE = -1
TS_KEY = "_collector_ts_epoch"
# Per-core TE counter rate above this is a reset artifact (runtime load re-initialises
# the counters near 2**64); real rates observed top out ~6e13/s.
TE_RESET_RATE = 1e16
# The environment overrides exist for tests; leave them unset on a real instance.
SYSFS_ROOT = Path(os.environ.get("NEURON_SYSFS_ROOT", "/sys/devices/virtual/neuron_device"))
NEURON_MONITOR = os.environ.get("NEURON_MONITOR_BIN", "/opt/aws/neuron/bin/neuron-monitor")
CHIPS = {"trn1": "Trainium1", "trn1n": "Trainium1", "trn2": "Trainium2", "trn3": "Trainium3",
         "inf2": "Inferentia2"}
MEM_CATEGORIES = [
    "tensors", "model_code", "model_shared_scratchpad", "nonshared_scratchpad",
    "constants", "collectives", "runtime_memory", "dma_rings", "driver_memory",
    "notifications", "uncategorized",
]
APP_COUNTERS = ["flop_count", "inference_count", "nc_time_in_use", "model_load_count",
                "reset_req_count", "reset_fail_count"]


def _read(path: Path, default=None):
    try:
        return path.read_text().strip()
    except OSError:
        return default


def _read_int(path: Path, default=0) -> int:
    v = _read(path)
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def instance_type() -> str:
    """For example trn1.2xlarge. Nitro instances expose it as the DMI product name."""
    return os.environ.get("INSTANCE_TYPE") or _read(Path("/sys/devices/virtual/dmi/id/product_name"), "")


def chip_name(driver_name: str) -> str:
    """Chip name from the instance type, so names do not depend on driver wording."""
    return CHIPS.get(instance_type().split(".")[0], driver_name)


def _dirs(path: Path):
    """Sorted entries, or none: older chips lack some of the Trainium2 counters."""
    return sorted(path.iterdir()) if path.is_dir() else []


# --------------------------------------------------------------------------- sysfs
class NeuronSysfs:
    """Reads one Neuron device's driver counters. Cumulative counters are diffed
    between consecutive samples to give rates / busy fractions."""

    def __init__(self, device_index: int = 0):
        self.root = SYSFS_ROOT / f"neuron{device_index}"
        if not self.root.is_dir():
            raise SystemExit(f"no Neuron device at {self.root}")
        self.cores = sorted(
            int(p.name[len("neuron_core"):]) for p in self.root.glob("neuron_core*")
        )
        self.status_names = sorted(
            p.name for p in _dirs(self.root / f"neuron_core{self.cores[0]}" / "stats/application/status")
        )
        self._prev = None  # (t, raw counters)

    def identity(self) -> dict:
        r = self.root
        return {
            "device_name": _read(r / "info/architecture/device_name", "Trainium"),
            "arch_type": _read(r / "info/architecture/arch_type", ""),
            "serial_number": _read(r / "info/serial_number", ""),
            "fw_build": _read(r / "info/fw_build", ""),
            "fw_api_version": _read(r / "info/fw_api_version", ""),
            "driver_version": _read(Path("/sys/module/neuron/version"), "unknown"),
            "physical_core_count": len(self.cores),
        }

    def _pe_counters(self, core: int):
        """tensor_engine/pe_cntrs -> summed (mm_active, wl_active, idle) cycles and
        the number of row groups (each group's counters advance at the TE clock)."""
        txt = _read(self.root / f"neuron_core{core}/stats/hardware/tensor_engine/pe_cntrs", "")
        mm = wl = idle = 0
        groups = 0
        for line in txt.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) == 4:
                mm += int(parts[1]); wl += int(parts[2]); idle += int(parts[3])
                groups += 1
        return mm, wl, idle, groups

    def _throttle_pct(self, core: int):
        txt = _read(self.root / f"neuron_core{core}/stats/hardware/ham_throttle/throttle", "")
        def pct(field):
            m = re.search(field + r"=(\d+)/(\d+)", txt or "")
            return 100.0 * int(m.group(1)) / int(m.group(2)) if m else float("nan")
        return pct("mean"), pct("max")

    def sample(self) -> dict:
        t = time.monotonic()
        r = self.root
        raw = {}
        row = {}

        # --- per physical core
        thr, thr_max = [], []
        mem_used = mem_peak = 0
        mem_cat = {c: 0 for c in MEM_CATEGORIES}
        host_present = 0
        for c in self.cores:
            cr = r / f"neuron_core{c}"
            raw[f"pe{c}"] = self._pe_counters(c)
            for name in APP_COUNTERS:
                raw[f"{name}{c}"] = _read_int(cr / f"stats/application/other_info/{name}/total")
            for name in self.status_names:
                raw[f"st_{name}{c}"] = _read_int(cr / f"stats/application/status/{name}/total")
            # NOTE: in this driver device_mem/<x>/total tracks the CURRENT allocation
            # (matches neuron-monitor's runtime memory); `present` stays ~4 KiB.
            mem_used += _read_int(cr / "stats/memory_usage/device_mem/total")
            mem_peak += _read_int(cr / "stats/memory_usage/device_mem/peak")
            for cat in MEM_CATEGORIES:
                mem_cat[cat] += _read_int(cr / f"stats/memory_usage/device_mem/{cat}/total")
            host_present += _read_int(cr / "stats/memory_usage/host_mem/total")
            t_mean, t_max = self._throttle_pct(c)
            thr.append(t_mean); thr_max.append(t_max)

        row["neuron_mem_used_bytes"] = mem_used
        row["neuron_mem_peak_mb"] = mem_peak / 2**20
        for cat, v in mem_cat.items():
            row[f"neuron_mem_{cat}_mb"] = v / 2**20
        dev_host = sum(_read_int(p / "total")
                       for p in _dirs(r / "stats/memory_usage/host_mem") if p.is_dir())
        row["neuron_host_mem_mb"] = (host_present + dev_host) / 2**20
        row["neuron_ham_throttle_mean_pct"] = sum(thr) / len(thr)
        row["neuron_ham_throttle_max_pct"] = max(thr_max)

        # --- power: per-die utilisation in basis points of peak, plus 60 s summary
        dies = []
        for line in (_read(r / "stats/hardware/power/utilization_raw", "") or "").splitlines()[1:]:
            parts = line.split(",")
            if len(parts) >= 2:
                dies.append(int(parts[1]) / 100.0)
        for i, v in enumerate(dies):
            row[f"neuron_power_util_die{i}_pct"] = v
        row["neuron_power_util_pct"] = sum(dies) / len(dies) if dies else float("nan")
        summ = (_read(r / "stats/hardware/power/utilization", "") or "").split(",")
        if len(summ) == 5 and summ[0] == "POWER_STATUS_VALID":
            row["neuron_power_util_win_min_pct"] = float(summ[2])
            row["neuron_power_util_win_max_pct"] = float(summ[3])
            row["neuron_power_util_win_avg_pct"] = float(summ[4])

        # --- health
        for p in _dirs(r / "health_status/ecc_counters"):
            row[f"neuron_ecc_{p.name}"] = _read_int(p)
        row["neuron_hw_error_event"] = _read_int(r / "health_status/hw_error_event")

        # --- rates from cumulative counters
        if self._prev is not None:
            t0, prev = self._prev
            dt = max(t - t0, 1e-6)
            # Tensor-engine pe_cntrs: raw per-second rates, units as the driver counts
            # them (idle advances ~2.4e9/s on an idle core; mm_active advances ~1e12+/s
            # under load, so it is not plain cycles -- do not read it as a percent).
            # Counters reset when a runtime loads a core -> negative delta -> NaN.
            agg = {"mm": [], "wl": [], "idle": []}
            for c in self.cores:
                cur, old = raw[f"pe{c}"], prev[f"pe{c}"]
                for j, key in enumerate(("mm", "wl", "idle")):
                    d = cur[j] - old[j]
                    # no row groups = this chip has no such counters: missing, not zero
                    v = d / dt if d >= 0 and cur[3] else float("nan")
                    if v > TE_RESET_RATE:  # counter reset/reload artifact
                        v = float("nan")
                    row[f"neuron_nc{c}_te_{key}_cntr_per_s"] = v
                    agg[key].append(v)
            for key, vals in agg.items():
                ok = [v for v in vals if v == v]
                row[f"neuron_te_{key}_cntr_per_s"] = sum(ok) if ok else float("nan")

            def rate(name):
                return sum(max(raw[f"{name}{c}"] - prev[f"{name}{c}"], 0) for c in self.cores) / dt

            row["neuron_flops_per_s"] = rate("flop_count")
            row["neuron_exec_per_s"] = rate("inference_count")
            row["neuron_nc_time_in_use_rate"] = rate("nc_time_in_use")
            row["neuron_model_loads_per_s"] = rate("model_load_count")
            row["neuron_exec_success_per_s"] = rate("st_success")
            row["neuron_exec_error_per_s"] = sum(
                rate(f"st_{n}") for n in self.status_names if n != "success")
        self._prev = (t, raw)
        return row


# ------------------------------------------------------------------ neuron-monitor
class NeuronMonitorStream:
    """Runs neuron-monitor at 1 s, tees raw JSON to a file, keeps the latest report."""

    CONFIG = {
        "period": "1s",
        "neuron_runtimes": [{
            "tag_filter": ".*",
            "metrics": [{"type": "neuroncore_counters"}, {"type": "memory_used"},
                        {"type": "neuron_runtime_vcpu_usage"}, {"type": "execution_stats"}],
        }],
        "system_metrics": [{"type": "vcpu_usage"}, {"type": "memory_info"},
                           {"type": "neuron_hw_counters"}],
    }

    def __init__(self, raw_path: Path):
        self.raw_path = raw_path
        self.latest = None
        self.latest_t = 0.0
        self.hardware = {}
        self._lock = threading.Lock()
        self._proc = None
        self._thread = None

    def start(self):
        if not os.access(NEURON_MONITOR, os.X_OK):
            return False
        cfg = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(self.CONFIG, cfg); cfg.close()
        self._proc = subprocess.Popen([NEURON_MONITOR, "-c", cfg.name],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                      text=True, bufsize=1)
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        return True

    def _pump(self):
        with open(self.raw_path, "w") as raw:
            for line in self._proc.stdout:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    raw.write(line)
                    continue
                # neuron-monitor records carry no timestamp; stamp arrival time so the
                # raw stream can be time-joined to the parquet later.
                d[TS_KEY] = time.time()
                raw.write(json.dumps(d) + "\n")
                with self._lock:
                    self.latest, self.latest_t = d, time.monotonic()
                    if d.get("neuron_hardware_info"):
                        self.hardware = d["neuron_hardware_info"]

    def stop(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(5)

    def sample(self, n_logical_cores: int, device: int = 0) -> dict:
        """Core columns cover `device` only (core ids run across all devices on the
        host). Execution, latency, runtime memory and vCPU columns cover the host."""
        with self._lock:
            d, age = self.latest, time.monotonic() - self.latest_t
        row = {"nmon_live": int(d is not None and age < 3.0)}
        if d is None or age >= 3.0:
            return row
        runtimes = [rt for rt in (d.get("neuron_runtime_data") or []) if not rt.get("error")]
        row["nmon_runtime_count"] = len(runtimes)

        # Every runtime (= one training rank) lists ALL cores of the device but only its
        # own core is non-zero, so aggregate per core with max across runtimes.
        core_util, core_fields = {}, {}
        completed = errs = 0
        lat = {"total_p50": [], "total_p99": [], "device_p50": [], "device_p99": []}
        rt_host = rt_dev = 0
        vcpu_user = vcpu_sys = 0.0
        for rt in runtimes:
            rep = rt.get("report") or {}
            ncc = (rep.get("neuroncore_counters") or {}).get("neuroncores_in_use") or {}
            for cid, vals in ncc.items():
                dev, cid = divmod(int(cid), n_logical_cores or 1)
                if dev != device:
                    continue
                for k, v in (vals or {}).items():
                    if isinstance(v, (int, float)):
                        key = f"nmon_nc{cid}_{k}"
                        core_fields[key] = max(v, core_fields.get(key, v))
                u = (vals or {}).get("neuroncore_utilization")
                if isinstance(u, (int, float)):
                    core_util[cid] = max(u, core_util.get(cid, u))
            ex = rep.get("execution_stats") or {}
            period = ex.get("period") or 1.0
            summ = ex.get("execution_summary") or {}
            completed += (summ.get("completed") or 0) / period
            errs += sum((v or 0) for k, v in summ.items() if k != "completed") / period
            ls = ex.get("latency_stats") or {}
            for kind in ("total", "device"):
                pct = ls.get(f"{kind}_latency") or {}
                for p in ("p50", "p99"):
                    if isinstance(pct.get(p), (int, float)):
                        lat[f"{kind}_{p}"].append(pct[p])
            mu = ((rep.get("memory_used") or {}).get("neuron_runtime_used_bytes") or {})
            rt_host += mu.get("host") or 0
            rt_dev += mu.get("neuron_device") or 0
            vc = ((rep.get("neuron_runtime_vcpu_usage") or {}).get("vcpu_usage") or {})
            vcpu_user += vc.get("user") or 0.0
            vcpu_sys += vc.get("system") or 0.0

        row["nmon_nc_util_pct"] = (sum(core_util.values()) / n_logical_cores) if n_logical_cores else 0.0
        row["nmon_cores_in_use"] = sum(1 for u in core_util.values() if u > 0)
        row.update(core_fields)
        # sum effective/model FLOPs over cores when neuron-monitor reports them
        for fld in ("flops", "effective_flops", "model_flops"):
            vals = [v for k, v in core_fields.items() if k.endswith(f"_{fld}")]
            if vals:
                row[f"nmon_{fld}_total"] = sum(vals)
        row["nmon_exec_completed_per_s"] = completed
        row["nmon_exec_errors_per_s"] = errs
        for k, v in lat.items():
            row[f"nmon_latency_{k}_s"] = sum(v) / len(v) if v else float("nan")
        row["nmon_runtime_host_mem_mb"] = rt_host / 2**20
        row["nmon_runtime_device_mem_mb"] = rt_dev / 2**20
        row["nmon_runtime_vcpu_user_pct"] = vcpu_user
        row["nmon_runtime_vcpu_system_pct"] = vcpu_sys
        return row


# ------------------------------------------------- full (lossless) monitor flatten
def _walk_numeric(obj, prefix, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk_numeric(v, f"{prefix}_{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_numeric(v, f"{prefix}_{i}", out)
    elif isinstance(obj, bool):
        out[prefix] = int(obj)
    elif isinstance(obj, (int, float)):
        out[prefix] = obj


def flatten_monitor_record(d: dict) -> dict:
    """Every numeric leaf of one neuron-monitor record as a column. Runtimes are
    indexed by sorted runtime tag (stable for a run): nmon_raw_rt<i>_<path>;
    system metrics: nmon_raw_sys_<path>."""
    out = {}
    rts = sorted(d.get("neuron_runtime_data") or [], key=lambda r: str(r.get("neuron_runtime_tag")))
    for i, rt in enumerate(rts):
        out[f"nmon_raw_rt{i}_pid"] = rt.get("pid")
        _walk_numeric(rt.get("report") or {}, f"nmon_raw_rt{i}", out)
    _walk_numeric(d.get("system_data") or {}, "nmon_raw_sys", out)
    return out


def load_monitor_jsonl(path: Path) -> pd.DataFrame:
    recs = []
    with open(path) as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            r = flatten_monitor_record(d)
            r[TS_KEY] = d.get(TS_KEY)
            recs.append(r)
    return pd.DataFrame(recs)


def merge_full_monitor(df: pd.DataFrame, raw: pd.DataFrame, tolerance_s: float = 3.0) -> pd.DataFrame:
    """As-of join (latest record at or before each sample, <= tolerance old), the
    same freshness rule the live sampler uses."""
    if raw.empty or raw[TS_KEY].isna().all():
        return df
    raw = raw.dropna(subset=[TS_KEY]).sort_values(TS_KEY)
    cols = [c for c in raw.columns if c != TS_KEY]
    raw[cols] = raw[cols].astype("float64")
    merged = pd.merge_asof(df.sort_values("timestamp_epoch"), raw, left_on="timestamp_epoch",
                           right_on=TS_KEY, direction="backward", tolerance=tolerance_s)
    return merged.drop(columns=[TS_KEY])


# ----------------------------------------------------------------------- collector
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="workload_label column value")
    ap.add_argument("--device", default="all", help="device index, or all (one row per device per second)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds (default 1 Hz)")
    ap.add_argument("--duration", type=float, default=0, help="seconds; 0 = run until the command exits")
    ap.add_argument("--output-dir", default="outputs/telemetry")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- <workload command>")
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd and args.duration <= 0:
        ap.error("give --duration or a workload command after --")

    if args.device == "all":
        devices = sorted(int(p.name[6:]) for p in SYSFS_ROOT.glob("neuron[0-9]*"))
    else:
        devices = [int(args.device)]
    if not devices:
        raise SystemExit(f"no Neuron devices under {SYSFS_ROOT}")
    sysfs = {d: NeuronSysfs(d) for d in devices}
    idents = {d: s.identity() for d, s in sysfs.items()}
    ident = idents[devices[0]]
    n_phys = len(sysfs[devices[0]].cores)
    gpu_name = f"AWS {chip_name(ident['device_name'])}"
    run_id = uuid.uuid4().hex[:8]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.label}_{re.sub(r'[^A-Za-z0-9]+', '_', gpu_name)}_{run_id}_{stamp}"
    paths = {k: out_dir / f"{stem}{ext}" for k, ext in
             [("parquet", ".parquet"), ("monitor", ".neuron_monitor.jsonl"),
              ("log", ".workload.log"), ("meta", ".meta.json")]}

    mon = NeuronMonitorStream(paths["monitor"])
    mon_ok = mon.start()
    time.sleep(1.5)  # let neuron-monitor emit its first report (hardware info)
    hw = mon.hardware
    n_logical = int(hw.get("neuroncore_per_device_count") or n_phys)
    mem_total_mb = int(hw.get("neuron_device_memory_size") or 0) // 2**20 or UNAVAILABLE

    proc = logf = None
    if cmd:
        logf = open(paths["log"], "w")
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        print(f"[telemetry] workload pid {proc.pid}: {' '.join(cmd)}", flush=True)
    print(f"[telemetry] {len(devices)} x {gpu_name} ({n_logical} logical / {n_phys} physical cores each) "
          f"-> {paths['parquet']}", flush=True)

    stop = {"flag": False}
    def _sig(signum, _frame):
        stop["flag"] = True
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signum)
    signal.signal(signal.SIGINT, _sig); signal.signal(signal.SIGTERM, _sig)

    psutil.cpu_percent(None)
    rows = []
    for s in sysfs.values():
        s.sample()  # prime the cumulative counters
    ticks = 0
    t_start = time.monotonic()
    next_t = t_start + args.interval
    while not stop["flag"]:
        time.sleep(max(0.0, next_t - time.monotonic()))
        next_t += args.interval
        now = datetime.now(timezone.utc)
        ticks += 1
        vm = psutil.virtual_memory()
        cpu = psutil.cpu_percent(None)
        for d in devices:
          s = sysfs[d].sample()
          m = mon.sample(n_logical, d) if mon_ok else {"nmon_live": 0}
          rows.append({
            "gpu_index": d,
            "timestamp_utc": now.isoformat(),
            "timestamp_epoch": now.timestamp(),
            "gpu_utilization_pct": m.get("nmon_nc_util_pct", 0.0),
            "mem_utilization_pct": UNAVAILABLE,
            "mem_used_mb": s["neuron_mem_used_bytes"] // 2**20,
            "mem_total_mb": mem_total_mb,
            "power_draw_w": UNAVAILABLE,
            "temperature_c": UNAVAILABLE,
            "sm_clock_mhz": UNAVAILABLE,
            "mem_clock_mhz": UNAVAILABLE,
            "pcie_tx_mbps": UNAVAILABLE,
            "pcie_rx_mbps": UNAVAILABLE,
            "encoder_util_pct": UNAVAILABLE,
            "decoder_util_pct": UNAVAILABLE,
            "fan_speed_pct": UNAVAILABLE,
            **{k: v for k, v in s.items() if k != "neuron_mem_used_bytes"},
            **m,
            "host_cpu_util_pct": cpu,
            "host_mem_used_mb": (vm.total - vm.available) // 2**20,
            "host_mem_total_mb": vm.total // 2**20,
          })
        if ticks % 30 == 0:
            r = rows[-1]
            print(f"[telemetry] t={ticks*args.interval:.0f}s util={r['gpu_utilization_pct']:.1f}% "
                  f"flops/s={r.get('neuron_flops_per_s', float('nan')):.3g} "
                  f"power={r['neuron_power_util_pct']:.1f}%pk hbm={r['mem_used_mb']}MB", flush=True)
        if proc is not None and proc.poll() is not None:
            break
        if args.duration > 0 and time.monotonic() - t_start >= args.duration:
            break

    rc = None
    if proc is not None:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
        rc = proc.wait()
        logf.close()
    mon.stop()

    df = pd.DataFrame(rows)
    n_curated = df.shape[1]
    # Per-runtime fields for 16 devices would be tens of thousands of columns, so with
    # several devices they stay in the .neuron_monitor.jsonl file only.
    if mon_ok and len(devices) == 1 and paths["monitor"].exists():
        df = merge_full_monitor(df, load_monitor_jsonl(paths["monitor"]))
    host = socket.gethostname()
    uuids = {d: i["serial_number"] or f"{host}-neuron{d}" for d, i in idents.items()}
    df = df.copy().assign(workload_label=args.label, run_id=run_id, gpu_name=gpu_name,
                   gpu_uuid=df["gpu_index"].map(uuids), driver_version=ident["driver_version"],
                   hostname=host, vendor="AWS", instance_type=instance_type()).copy()
    meta = {
        "collector": "telemetry/collect_neuron_telemetry.py",
        "label": args.label, "run_id": run_id, "command": cmd, "returncode": rc,
        "interval_sec": args.interval, "samples": ticks,
        "instance_type": instance_type(), "devices": devices,
        "identity": ident, "neuron_hardware_info": hw,
        "sources": {"sysfs": str(SYSFS_ROOT), "neuron_monitor": mon_ok},
        "unavailable_columns": [c for c in df.columns if (df[c] == UNAVAILABLE).all()],
        "notes": {
            "gpu_utilization_pct": "neuron-monitor neuroncore_utilization, max over runtimes per core, mean over all logical cores",
            "neuron_power_util_pct": "driver power utilisation, % of peak (basis points / 100), mean of dies; no watts exposed",
            "neuron_te_*_cntr_per_s": "raw tensor-engine counter rates; units undocumented; per-core rate > 1e16/s (counter reset on runtime load) -> NaN",
            "nmon_raw_*": "every numeric neuron-monitor leaf, lossless; rt<i> = runtime sorted by tag",
        },
        "columns": {"total": int(df.shape[1]), "curated": int(n_curated),
                    "nmon_raw_lossless": sum(c.startswith("nmon_raw_") for c in df.columns)},
    }
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           b"neuron_meta": json.dumps(meta).encode()})
    pq.write_table(table, paths["parquet"])
    paths["meta"].write_text(json.dumps(meta, indent=2))
    print(f"[telemetry] wrote {len(df)} rows x {df.shape[1]} cols -> {paths['parquet']} "
          f"(workload rc={rc})", flush=True)
    sys.exit(rc or 0)


if __name__ == "__main__":
    main()
