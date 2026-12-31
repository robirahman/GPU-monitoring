# Notes for Claude sessions in this repository

The project detects ML training from basic GPU readings. The open problem is recognising training by programs the detector has never seen.

**On a machine with an NVIDIA GPU, the next job is in [diverse_corpus/README.md](diverse_corpus/README.md).** It has the findings so far, the commands in order, and what to do with the result.
Without a GPU, you can still run its tests and its analysis.

- Ask the user before renting machines, spending money, or running longer than that page says. Shut rented machines down when recording ends.
- Never train on, tune on or look at reserved test recordings: `diverse_corpus/recordings/test/`, and the H200 campaign's EfficientNet, OLMo, Pythia, Bark, DiT, OpenMM and RAPIDS runs.
- Don't add recordings to `data/`, because the training scripts there read everything in it. Don't overwrite saved detectors in `detectors/` or `classifier/models/`.
- Fix rules, thresholds and splits, and commit them, before looking at results. Report misses as plainly as hits.
- Recordings need Git LFS. Clone with `GIT_LFS_SKIP_SMUDGE=1`; everything together is 22 GB.
- The repository is public: no keys, private links or personal details.
