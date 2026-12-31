# Retrained single-GPU detector for the H200

Good on programs it knows, still weak on programs it doesn't. It is one random forest fitted on 2,430 windows from 115 long H200 recordings (calibration and pilot runs).

| | Old detector | Retrained |
|---|---:|---:|
| **Programs it knows, new recordings:** training caught at 1% false alarms | 1% | **95%** |
| **Programs it has never seen:** training caught at 1% false alarms | 1% | **10%** |
| Ranking quality on those unseen programs, AUC (0.5 is guessing) | 0.50 | 0.79 |
| **Reserved test programs, second look:** AUC | 0.29 (0.20–0.40) | **0.88** (0.84–0.93) |
| Training caught / false alarms there, at each detector's own threshold | 22% / 36% | 2.5% / 0.04% |

The first three rows average over four training programs (BERT, MLP, Qwen, ResNet), each scored by a detector that had not seen it, or not seen that recording.
The 10% comes almost entirely from BERT (36%); the other three are at 0 to 2%. The old detector had most of these programs in its training data, so its rows are flattering.

At the threshold it ships with, it catches 81% of training on known programs with 0.04% false alarms, and 12% on unseen ones.

## What to take from it

- **Long recordings fixed the start-up problem.** The older recordings alone catch at most 2% of training on known programs here. Adding them to the H200 ones made things slightly worse, so they were left out.
- **The threshold is too strict on the test programs.** One harmless program, CuPy Monte Carlo, looks just like training and pushed the threshold up to 0.83.
  With hindsight, a threshold giving 1% false alarms on the test runs would catch 22%, and 5% would catch 52%. Those numbers can't be claimed as results, because they use the test runs to set the threshold.
- **It depends on the program.** At that 5% setting it catches EfficientNet 98% of the time, Pythia 35% and OLMo 22%.
- **More kinds of programs are needed**, recorded for minutes rather than seconds. Four training programs are too few to learn what training looks like in general.
  [61 new programs](../../diverse_corpus/README.md) are ready to record.

It has only learned the H200, so don't use it on other GPUs.

## Use it

```bash
python scripts/score_recording.py --h200 my_recording.parquet
```

## Rebuild it

- `training_windows.parquet` holds every window used, plus the older NVIDIA ones for comparison. No reserved test program is in it.
- `compare.py` compares seven ways to retrain and applies a rule fixed beforehand: highest recall on unseen programs at 1% false alarms. Results are in `comparison.csv`.
- `fit.py` fits the winner and its threshold. A second fit gave a byte-identical model. `build.py` makes the table.
- Windows where two programs overlap are left out of the unseen test (1,049 of 10,237).
- A version with power, memory and clocks scaled to each GPU's limits did no better (AUC 0.79), and isn't in `compare.py`.

## The plan for the second look

**Second-look plan, fixed before scoring (31 December 2026).** The reserved H200 test programs were already scored once with the old detector, and that result prompted this retraining.
So this is a second look at the same runs, not a fresh test. It is done once, with `detector.joblib` and the threshold in `frozen.json` as they stand.

It was committed in `457bca48`, before the test runs were scored with this detector.
