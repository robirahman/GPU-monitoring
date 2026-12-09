# Trainium telemetry for GPU-monitoring

This folder collects 1 Hz telemetry on AWS Trainium (Neuron). The output parquets use
the same 20 shared columns as the NVML, AMD-SMI and TPU collectors in
[GPU-monitoring](https://github.com/robirahman/GPU-monitoring), so the classifier can
read them unchanged. The extra Neuron data is kept as well.

| file | what it does |
|---|---|
| `collect_neuron_telemetry.py` | collector. Wraps a workload command, or runs for a fixed `--duration` |
| `run_inference_workload.py` | starts `02_test_model.sh` and sends `POST /generate` requests to it for `--seconds` |
| `compare_vendors.py` | compares coverage and signals against parquets from other vendors |

```bash
python telemetry/collect_neuron_telemetry.py --label idle_baseline --duration 60
python telemetry/collect_neuron_telemetry.py --label smolvlm2_256m_vqa_train -- ./01_train.sh
python telemetry/collect_neuron_telemetry.py --label smolvlm2_256m_vqa_infer -- \
    python telemetry/run_inference_workload.py --seconds 180
python telemetry/compare_vendors.py --others <dir of GPU-monitoring parquets>
```

## What each run writes to `outputs/telemetry/`

- `<label>_AWS_Trainium2_<run_id>_<stamp>.parquet`: one row per second. The run's
  metadata is stored as JSON under the parquet schema key `neuron_meta`.
- `.workload.log`: the full stdout and stderr of the workload.
- `.neuron_monitor.jsonl`: the raw neuron-monitor stream. Each line gets an arrival
  timestamp, `_collector_ts_epoch`; nothing else is changed.
- `.meta.json`: the same metadata as `neuron_meta`, as a separate file.

## Columns

These sources need no profiler and no changes to the workload.

- **Shared schema.** `gpu_utilization_pct` is the mean `neuroncore_utilization` over
  all logical cores. `mem_used_mb` and `mem_total_mb` come from HBM. The remaining
  shared columns (power in watts, temperature, clocks, PCIe, encoder/decoder, fan) are
  set to `-1` because Trainium does not expose them, the same convention as the TPU port.
- **`neuron_*`, from driver sysfs.** These columns include:
  - power utilization per die, as a percentage of peak (not watts)
  - throttle level
  - FLOP, execution and error counter rates
  - HBM use by category (tensors, model code, scratchpad, collectives, ...)
  - raw tensor-engine counter rates for each physical core
  - ECC counts
- **`nmon_*`, curated from neuron-monitor.** These columns include:
  - utilization and effective FLOPs for each core
  - executions per second and latency percentiles
  - runtime memory and runtime vCPU use
- **`nmon_raw_*`, lossless.** Every numeric field in the neuron-monitor stream,
  including per-rank and per-loaded-graph memory. `rt<i>` is a runtime (one training
  rank), sorted by runtime tag.

## Caveats

- In this driver, `device_mem/*/total` is the current allocation. `present` stays at
  about 4 KiB.
- The tensor-engine counters (`neuron_*_te_*_cntr_per_s`) use undocumented units.
  `idle` advances at about 2.4e9/s on an idle core, and `mm_active` at about 1e13/s
  under load, so `mm_active` is not a cycle count. The counters are re-initialised
  when a runtime loads; that sample is set to NaN.
- Each runtime lists every core on the device, but only its own core is non-zero.
  Per-core values are aggregated with the max across runtimes.
