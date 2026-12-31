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

## Running on trn1, trn2, trn3 or inf2

`queue_neuron.sh` detects the chip, rank count and software stack, then collects the
standard workload set. It skips cells that already have enough good runs.

```bash
DUR=60 REPS=1 PREFIX=smoke_ scripts/trainium/queue_neuron.sh      # quick check first
S3_DEST=s3://<bucket>/neuron/trn1 scripts/trainium/queue_neuron.sh  # real collection
```

| instance | chip | stack | machine image |
|---|---|---|---|
| trn1, inf2 | Trainium1, Inferentia2 | PyTorch/XLA | Neuron DLAMI with PyTorch 2.9 (or older) |
| trn2, trn3 | Trainium2, Trainium3 | native torch-neuronx | Neuron DLAMI with torch-neuronx |

- Native torch-neuronx supports only Trainium2 and Trainium3, so results from the two
  stacks differ in software as well as chip.
- Inferentia2 runs no training cells. `infer_tinylm217m` is new, for all chips.
- Machines with several chips write one row per device per second. Execution, latency and
  runtime memory columns then cover the whole host, and per-runtime fields stay in the
  `.neuron_monitor.jsonl` file.
- In `trnT<N>`, N is the number of ranks on the whole machine.
- `launch_smoke.sh`, run from CloudShell, starts a trn1 or inf2 machine, runs the quick check,
  saves results to S3 and terminates the machine. It needs this branch on GitHub. AWS stopped
  publishing new PyTorch 2.9 images after Neuron SDK 2.31, so it looks up the newest one left.
- **Status, 2026-12-30:** tested on a simulated two-chip trn1 and with PyTorch/XLA on a
  CPU, one process. Not yet run on a Trainium1 or Inferentia2 chip.
- The SmolVLM2 runs still need `01_train.sh` and `02_test_model.sh` from the workshop checkout.
  `queue_campaign.sh`, `queue_tier1.sh` and `queue_tier2.sh` are the original Trainium2 queues.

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
