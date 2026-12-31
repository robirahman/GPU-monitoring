# H200 follow-up: the saved single-GPU detector on programs it has never seen

It fails. On the reserved test programs it catches 22% of training windows and wrongly flags 36% of the others, which is worse than guessing.

| 30-second windows flagged as training | Test programs (new to the detector) | Calibration programs (some familiar) |
|---|---:|---:|
| Training windows caught | **22%** (13–34%) | 27% (18–38%) |
| Ordinary, undisguised training only | 36% | 22% |
| Other windows wrongly flagged | **36%** (33–40%) | 23% (18–27%) |
| Normal operation only, no training at all | 37% (33–41%) of 33 hours | 24% (19–28%) of 31 hours |
| Ranking quality, AUC (0.5 is guessing) | 0.29 | 0.52 |

Ranges are 95% intervals. With the threshold set for 1% false alarms on the calibration runs, the test runs give 1.7% false alarms (0.9–2.5%), but only 1.0% of training is caught (0.4–2.1%).

Results differ a lot by program: ordinary EfficientNet training is caught 99% of the time, OLMo 6% and Pythia 6%. That's three programs, so don't read much into the 36% average.

## Why

The detector learned what programs look like while they start up. It misses even ResNet and BERT here (7% and 6% of ordinary training windows), although both are in its training data.
Those older H200 recordings last only 23 to 66 seconds, so they are mostly start-up: a typical ResNet window averages 45% GPU use and 278 W, with large swings. In the new recordings it runs steadily at 100% and 406 W for minutes.

Checked on calibration runs only:

- **Not a sensor or unit mismatch.** Replacing the new values for memory activity, PCIe traffic and power with the old ones restores most of the detector's confidence. Sensors missing from the new recordings make no difference.
- **Not the 20 seconds of idle and marker load before each program.** Cutting that off changes AUC only from 0.52 to 0.57.

So a better single-GPU detector needs long, steady recordings in its training data.

## Second look, with a retrained detector

[A detector retrained on the calibration and pilot runs](../../detectors/single_gpu_2026-12-31/README.md) ranks the test windows far better: AUC 0.88 (0.84–0.93), up from 0.29.
Its threshold was too strict, though: it catches 2.5% of training with 0.04% false alarms. This was the second and last planned look at the test runs, so it is weaker evidence than the first.

## The plan as it was fixed beforehand

**Plan, fixed before any test run was scored (31 December 2026).** The test programs are EfficientNet, OLMo, Pythia, Bark, DiT, OpenMM and RAPIDS.
None of them appears in the detector's training data.

- Detector: `classifier/models/honest_detector.joblib`, as saved. The two pilot detectors in `detectors/` need multi-server jobs, so they can't be used here.
- Main result: the detector's own decision on every 30-second window. Share of training windows caught, and share of other windows wrongly flagged.
- Second result: the same with the threshold in `threshold.json`, set on the calibration runs for 1% false alarms.
- A window is training if an optimizer update ran on the GPU inside it. Intervals resample whole runs.
- The test runs are scored once. Nothing is changed afterwards.

It was committed in `f369f37c`, before the test runs were scored.

## Files

- `test.parquet`, `calibration.parquet`, `pilot.parquet`: one row per window, with the truth, the decision and the probability. `*_summary.csv`: the same by type of run.
- `test_retrained.parquet` and its summary: the second look.
- Recordings: `h200_campaign/nvml/`, 208 runs. They are kept outside `data/` so that no training script picks up the test programs.
- One test run (`tes_benign_24`) failed and was repeated. Both attempts are counted.

```bash
git lfs pull --include "h200_campaign/nvml/**,data/h200_followup/**"
python -m h200_campaign.score_nvml --partition test --out docs/h200_unseen_2026-12-31
```
