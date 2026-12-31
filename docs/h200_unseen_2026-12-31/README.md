# H200 follow-up: scoring the reserved test programs

**Plan, fixed before any test run was scored (31 December 2026).** The test programs are EfficientNet, OLMo, Pythia, Bark, DiT, OpenMM and RAPIDS.
None of them appears in the detector's training data.

- Detector: `classifier/models/honest_detector.joblib`, as saved. The two pilot detectors in `detectors/` need multi-server jobs, so they can't be used here.
- Main result: the detector's own decision on every 30-second window. Share of training windows caught, and share of other windows wrongly flagged.
- Second result: the same with the threshold in `threshold.json`, set on the calibration runs for 1% false alarms.
- A window is training if an optimizer update ran on the GPU inside it. Intervals resample whole runs.
- The test runs are scored once. Nothing is changed afterwards.
