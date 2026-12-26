# Trainium vs other accelerators: telemetry comparison

## 1. Coverage (1 Hz, always-on sources)

`live` = numeric, varies during the run, not the -1 sentinel. `live_kinds` collapses per-rank/core/die/CPU/graph copies of one metric into one. `shared_live` counts the 12 shared-schema signal columns.

| hardware | workload | samples | numeric_channels | live_channels | live_kinds | shared_live | native_live |
|---|---|---|---|---|---|---|---|
| AWS Trainium2 | idle_baseline | 60 | 192 | 65 | 19 | 0 | 65 |
| AWS Trainium2 | smolvlm2_256m_vqa_infer | 200 | 744 | 275 | 85 | 2 | 273 |
| AWS Trainium2 | smolvlm2_256m_vqa_train | 581 | 3930 | 1176 | 88 | 2 | 1174 |
| AMD Instinct MI300X VF | bert_sst2 | 35 | 24 | 19 | 19 | 6 | 13 |
| NVIDIA A100-SXM4-40GB | bert_sst2 | 65 | 12 | 8 | 8 | 8 | 0 |
| NVIDIA H100 80GB HBM3 | bert_sst2 | 34 | 15 | 8 | 8 | 8 | 0 |
| NVIDIA B200 | bert_sst2_ext | 64 | 22 | 15 | 15 | 7 | 8 |
| NVIDIA GeForce RTX 5090 | llm_train_smollm2_1p7b_lora | 342 | 12 | 10 | 10 | 10 | 0 |
| NVIDIA H200 NVL | llm_train_smollm2_1p7b_lora | 312 | 12 | 8 | 8 | 8 | 0 |
| AMD Radeon RX 9070 XT | lora_finetune_smollm2_135m | 45 | 15 | 10 | 10 | 8 | 2 |
| Google TPU v5e | tpuT8_train_fsdp1b_rep1 | 619 | 26 | 11 | 11 | 2 | 9 |

Live shared-schema columns per platform:

- **AWS Trainium2** (2/12): gpu_utilization_pct, mem_used_mb
- **AMD Instinct MI300X VF** (6/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, sm_clock_mhz, mem_clock_mhz
- **NVIDIA A100-SXM4-40GB** (8/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, temperature_c, sm_clock_mhz, pcie_tx_mbps, pcie_rx_mbps
- **NVIDIA H100 80GB HBM3** (8/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, temperature_c, sm_clock_mhz, pcie_tx_mbps, pcie_rx_mbps
- **NVIDIA B200** (7/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, temperature_c, pcie_tx_mbps, pcie_rx_mbps
- **NVIDIA GeForce RTX 5090** (10/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, temperature_c, sm_clock_mhz, mem_clock_mhz, pcie_tx_mbps, pcie_rx_mbps, fan_speed_pct
- **NVIDIA H200 NVL** (8/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, temperature_c, sm_clock_mhz, pcie_tx_mbps, pcie_rx_mbps
- **AMD Radeon RX 9070 XT** (8/12): gpu_utilization_pct, mem_utilization_pct, mem_used_mb, power_draw_w, temperature_c, sm_clock_mhz, mem_clock_mhz, fan_speed_pct
- **Google TPU v5e** (2/12): gpu_utilization_pct, mem_used_mb

## 2. Shared signals (active samples, util > 5%, when the run has > 10 of them; else whole run)

| hardware | workload | samples_used | active_only | util_mean | util_std | util_acf1 | mem_frac_mean | power_pct_mean | power_pct_std | power_acf1 | power_scale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AWS Trainium2 | idle_baseline | 60 | False | 0.00 | 0.00 | nan | 0.00 | 6.89 | 0.36 | 0.99 | % of peak (driver) |
| AWS Trainium2 | smolvlm2_256m_vqa_infer | 180 | True | 21.12 | 0.66 | -0.07 | 3.96 | 26.94 | 0.95 | 0.01 | % of peak (driver) |
| AWS Trainium2 | smolvlm2_256m_vqa_train | 541 | True | 71.76 | 8.16 | 0.51 | 80.00 | 50.98 | 23.71 | 0.15 | % of peak (driver) |
| AMD Instinct MI300X VF | bert_sst2 | 35 | False | 23.57 | 41.00 | 0.89 | 1.11 | 39.47 | 30.94 | 0.89 | % of 750 W TDP |
| NVIDIA A100-SXM4-40GB | bert_sst2 | 52 | True | 97.29 | 12.29 | 0.91 | 12.37 | 10.57 | 0.13 | 0.50 | % of 400 W TDP |
| NVIDIA H100 80GB HBM3 | bert_sst2 | 19 | True | 97.79 | 2.68 | -0.15 | 6.59 | 75.81 | 7.35 | 0.03 | % of 700 W TDP |
| NVIDIA B200 | bert_sst2_ext | 49 | True | 96.92 | 1.80 | 0.02 | 3.10 | 57.55 | 3.93 | -0.07 | % of 1000 W TDP |
| NVIDIA GeForce RTX 5090 | llm_train_smollm2_1p7b_lora | 301 | True | 69.89 | 3.56 | -0.07 | 19.01 | 62.30 | 3.61 | 0.92 | % of 575 W TDP |
| NVIDIA H200 NVL | llm_train_smollm2_1p7b_lora | 300 | True | 84.11 | 7.53 | 0.84 | 4.50 | 51.45 | 3.00 | 0.80 | % of 600 W TDP |
| AMD Radeon RX 9070 XT | lora_finetune_smollm2_135m | 43 | True | 69.35 | 43.38 | 0.94 | 18.78 | 53.96 | 34.32 | 0.94 | % of 304 W TDP |
| Google TPU v5e | tpuT8_train_fsdp1b_rep1 | 468 | True | 98.66 | 6.63 | 0.91 | 30.87 | nan | nan | nan | n/a |

## 3. Trainium-native signals by workload (median over active samples)

| workload | samples | cores busy | core util % (busy cores) | power % peak | power std | HW FLOP/s (driver) | effective FLOP/s (monitor) | graph execs/s | device latency p50 ms | device latency p99 ms | HBM tensors MB | HBM model code MB | loaded graphs (max/rank) | throttle mean % | host CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| idle_baseline | 60 | 0.00 | 0.00 | 6.83 | 0.36 | 0.00 | nan | 0.00 | nan | nan | 0.00 | 0.00 | 0.00 | 50.20 | 0.40 |
| smolvlm2_256m_vqa_infer | 180 | 1.00 | 84.62 | 26.77 | 0.95 | 1.53e+13 | 1.53e+13 | 4888.47 | 2.58 | 5.58 | 3790.00 | 18.00 | 18.00 | 55.78 | 12.55 |
| smolvlm2_256m_vqa_train | 541 | 4.00 | 71.28 | 48.81 | 23.71 | 9.95e+13 | 9.96e+13 | 11163.01 | 0.80 | 148.18 | 73252.06 | 370.83 | 33.00 | 60.39 | 47.60 |
