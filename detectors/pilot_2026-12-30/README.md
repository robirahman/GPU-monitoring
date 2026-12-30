# Detectors frozen for the new-workload pilot

These two detectors were fixed on 30 December 2026, before any pilot data existed, so the pilot is a fair test on programs neither has seen.
Don't refit them or change their thresholds; make a new folder instead.

| Detector | How it decides | Threshold | Training windows caught on held-out programs | False alarms |
|---|---|---:|---:|---:|
| `all` | Random forest on all 675 measurements | 0.976 | 33.2% | 1.0% |
| `average` | Mean of that forest and one using only the 385 measurements of shape, not size | 0.632 | 60.4% | 1.0% |

Both were trained on 19,298 windows from 479 multi-host jobs (106 programs). The results come from holding out one workload family at a time.
Each threshold is the level that 1% of held-out non-training windows exceed.
`average` was chosen after looking at those same results, so its 60% may be optimistic. Checking that is what the pilot is for.

## Score new recordings

```bash
python scripts/build_mn_window_cache.py --help
python detectors/pilot_2026-12-30/score.py WINDOWS.parquet --out results/pilot
```

`score.py` needs scikit-learn 1.7.2, checks the model files against `frozen.json`, and reports only programs that were not in the training data.
`SHA256SUMS` covers the code too; check it with `sha256sum -c SHA256SUMS` in this folder.
`fit.py` recreates the models: a second fit gave byte-identical files.
