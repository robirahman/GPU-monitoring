# Unseen-workload analysis, 2026-12-26

Existing recordings only; nothing new was collected. Question: how well does "is this training?" hold up on
workloads the detector never saw, and what would improve it?

## 1. Shape-only features do not beat the full feature set

October 13 mechanism holdout: 43 families, 479 multi-host jobs, 19,298 windows. The windows were rebuilt and match
October's identities and labels exactly, with the same 675 features. "All" is October's saved predictions; "shape-only" drops
absolute memory, power and utilization levels (385 features left).

Both use October's settings (300 trees, seed 0). As a check on the rebuilt features, a 100-tree refit of the *all* model on three
families moved the share of flagged windows by at most 1.2 points from October's saved predictions.

| | all | shape-only |
|---|---|---|
| training recall, windows | 69.2% | 68.1% |
| false alarms, windows | 11.2% | 15.8% |
| benign jobs with a false alarm | 49 of 273 | 111 of 273 |
| AUC | 0.893 | 0.843 |

September's finding (shape-only better on recall and false alarms) does not carry over to this larger set. The rise in benign-job
false alarms holds up in a family bootstrap (+7.3 to +36.3 points); the recall and window false-alarm differences do not.

The two models fail on different families. Shape-only fixes SDXL inference (93% to 0% false alarms) and DLRM (50% to 0%)
but breaks CNN inference (0% to 100%), collective-only jobs (0% to 60%) and sharded inference (0.2% to 48%).
Averaging them gives recall 60% vs 33% at a 1% window false-alarm rate, 95% interval on the gain [-0.4, +43] points.
**This combination was chosen after seeing test results**, so it is a hypothesis to test on new data, not a result.

## 2. Transfer across chips

Training vs not training, one accelerator at a time, using only signals both chips report. Balanced accuracy, 50% is chance.
"Known" = other runs of the same workloads may be in training. "Unseen" = the workload family is held out.
All-feature models; the full table with shape-only, AUC and intervals is `tables/transfer_table.csv`.

| trained on | tested on | known | unseen |
|---|---|---|---|
| NVIDIA | NVIDIA | 96.7% | 72.1% |
| TPU | TPU | 98.8% | 76.8% |
| AMD | MI300X / RX 9070 XT | 93.4% / 96.9% | 54.6% / 37.3% |
| NVIDIA | MI300X / RX 9070 XT | 76.4% / 59.3% | 69.4% / 60.1% |
| NVIDIA | TPU | 53.8% | 53.1% |
| NVIDIA | Trainium2 | 55.0% | 68.0% |
| TPU | Trainium2 | 92.2% | 59.2% |

- On the same chip, unseen workloads cost 22 to 25 points on NVIDIA and TPU.
- TPU to Trainium2 works only when the same workload programs were run on both.
- Thin data: MI300X has 31 labeled training windows from 4 families (its evasion runs have no step logs). The TPU, RX 9070 XT and
  Trainium2 sets have 3, 6 and 3 families containing training. Treat those rows as rough.
- Trainium2 was read from the `trainium` branch before it was merged. Its `trnT4_advtrain_satfiller_only` runs logged zero training steps
  and are scored here as not training. The name rule called them training at the time; it was fixed in the merge.

## 3. More kinds of workload help, at equal training volume

NVIDIA, unseen families, always 2,500 training windows, 6 random draws. Balanced accuracy is averaged over families.

| families in training | ~11 | ~21 | ~43 | ~86 |
|---|---|---|---|---|
| balanced accuracy | 60.6% | 67.0% | 71.8% | 76.6% |

Going from 43 to 86 families adds 4.8 points (95% interval 2.0 to 7.7), with no sign of levelling off.

## H200 follow-up recordings

They are single-GPU, so the detectors above were not scored on them. The saved single-GPU detector was, [and it failed](../h200_unseen_2026-12-31/README.md).

## Reproducing

`shape_only.predictions.parquet` holds the shape-only predictions, one row per window.

Set `UNSEEN_WORK` to a scratch directory with a `work/` subfolder and run from `scripts/`: `build_raw`, `build_rest_raw`, `build_rest_events`,
`build_win 3`, `build_stream 3`, `build_trn`, `prep_transfer`, then `blocks 0 1 shape`, `assemble`, `compare`, `matched`, `bootstrap`;
`transfer {AMD,TPU,NVIDIA}`, `transfer_report`; `curve {0,1,2}`, `curve_report`. `build_trn` expects a copy of
`data/trainium` under `$UNSEEN_WORK/trn/`. `fastfeat.py` is a faster copy of the repo's feature code; `check_fast.py` compares the two
(81 windows, five chip types, no mismatches).
