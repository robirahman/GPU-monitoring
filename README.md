# Detecting Hidden ML Training With Zero-Overhead Telemetry

Can you tell from a GPU's basic readings (power, memory, utilization, clocks) whether it is training an AI model, even when the operator is trying to hide it?
This repository has the recordings, the detectors, and the programs used to try to fool them.

- **Paper:** Rahman and Tajdari, *Detecting Hidden ML Training With Zero-Overhead Telemetry*, NeurIPS 2026: [PDF](report/neurips2026/GPU-telemetry-NeurIPS2026.pdf), [arXiv](https://arxiv.org/abs/2606.19262)
- **Every workload and evasion strategy, explained:** [docs/workloads_and_evasion_strategies.md](docs/workloads_and_evasion_strategies.md)

## What we know so far

- The detector is 98.7% accurate at spotting training across the paper's whole dataset: 9 GPU models and 22 families of evasion strategy.
- Workloads it has never seen are much harder. Accuracy falls to 12–91% on the most difficult unexpected or disguised ones.
- On multi-server jobs from unseen workload families, the standard detector catches 33% of training windows at a 1% false alarm rate.
  A variant that also looks at the shape of the signals catches 60%, but that still has to be confirmed on new programs
  ([analysis](docs/unseen_workloads_2026-12-26/README.md), [frozen detectors](detectors/pilot_2026-12-30/README.md)).
- The saved single-GPU detector does not work on long recordings of new programs. On H200 recordings it caught 22% of training on unseen programs
  and wrongly flagged 36% of everything else ([test](docs/h200_unseen_2026-12-31/README.md)). Treat `scripts/score_recording.py` as a demo.
- Retraining it on long H200 recordings catches 95% of training at a 1% false alarm rate for programs it knows, but only 10% for programs it doesn't
  ([retrained detector](detectors/single_gpu_2026-12-31/README.md)). Recognising unfamiliar programs is the open problem.
- **Next step:** record [61 new programs on one H200](diverse_corpus/README.md), written to find out whether more variety fixes that. They haven't run on a GPU yet.

## Get the code without 22 GB of data

The recordings are stored with [Git LFS](https://git-lfs.com). Clone without them, then fetch only what you need:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/robirahman/GPU-monitoring.git
```

```bash
cd GPU-monitoring && git lfs pull --include "data/bert_sst2_NVIDIA_*"
```

Scoring recordings needs no GPU, only a few packages (Python 3.10 or newer):

```bash
pip install pandas==2.3.3 scikit-learn==1.7.2 pyarrow scipy
```

```bash
python scripts/score_recording.py data/bert_sst2_NVIDIA_*.parquet
```

Making recordings needs an NVIDIA GPU and the full set of packages. For AMD, see [docs/AMD_PORT.md](docs/AMD_PORT.md).

```bash
pip install -r requirements_v2.txt
```

## Try to fool the detector

Useful for projects like the adversarial workload track of Apart Research's
[AI Verification Grand Challenge](https://apartresearch.com/grand-challenges/ai-verification). This is not the challenge's official test setup.

**1. Record a program.** Give it any label, and put your command after `--`:

```bash
python scripts/run_workload.py --workload my_disguise -- python my_training_script.py
```

The recording is saved in `data/`. `python scripts/run_workload.py --list` shows the built-in workloads, which run by name.

**2. Score it.** This prints how many 30-second windows look like training, inference or something else:

```bash
python scripts/score_recording.py data/my_disguise_*.parquet
```

**3. Compare with existing attempts.** Each evasion program lists its options with `--help`:

| Program in `workloads/` | Idea |
|---|---|
| `adversarial_training.py`, `adversarial_advanced.py` | Change training's timing, memory use, clocks or batch pattern |
| `adversarial_round2.py`, `adversarial_composite.py` | Imitate other workloads, react to live readings, or combine tricks |
| `adversarial_round3.py`, `adversarial_ddp.py` | Hide training steps among inference, on one GPU or several |
| `adversarial_round4.py` | Exploit gaps found by leaving out one strategy at a time |
| `adversarial_whitebox.py` | Train large models with full knowledge of the detector |
| `adversarial_symgemm.py` | Rewrite the backward pass to look like more forward passes |
| `adversarial_multinode.py`, `adversarial_multinode_pipeline.py` | Disguise training that runs across two servers |

Tips for a convincing result:

- **Show that the model still learns.** A disguise that stops training from working hasn't hidden anything.
- **Record honest inference on the same GPU as well.** The detector makes mistakes there too, especially on hardware it knows less well.
- **Print a `STEP` line for each training or inference step** (see `workloads/_step.py`), so every window can be labelled by what really ran.

## Rebuild the paper's results

These need all the recordings (`git lfs pull`) and a computer with plenty of memory:

```bash
python -m classifier.twostage --train
```

```bash
python -m classifier.leave_one_strategy_out --classifier twostage
```

The `regen_*.py` and `plot_*.py` scripts redraw the figures in `report/figures/`. `regen_roofline.py` and `regen_wall_power_scatter.py` need no recordings.

## Where things are

| Folder | Contents |
|---|---|
| `workloads/` | Every program we record: training, inference, scientific computing, mining, rendering and evasion attempts |
| `scripts/` | Recording and scoring tools; `scripts/gcp/` runs two-server collections on Google Cloud |
| `classifier/` | Feature extraction, detectors, labels and evaluations |
| `detectors/` | Frozen detectors for tests on new workloads |
| `data/`, `logs/` | Recordings and the program logs that label them |
| `docs/` | Results and audits; start with the [data inventory](docs/data_inventory_2026-11-13.md) |
| `h200_campaign/`, `experiments/`, `sensor_logs/` | Four-sensor H200 recordings and physical-sensor experiments |
| `week4/`, `week5/`, `week7/` | Early recordings and the programs that made them |
| `gcs_c_quarantine/`, `gcs_c_excluded_markers/`, `gcs_runs_manifest/` | Records of invalid runs. Don't train on these |
| `report/` | Paper and figures |

## What to keep in mind

- Results on the recordings used for training look better than they should. Test on programs the detector hasn't seen.
- Label by what ran, not by a program's name. Windows count as training only if weights were being updated.
- Most recordings are from NVIDIA GPUs, sampled about once a second. Coverage of AMD, TPU and Trainium is thinner.

## Citing

```bibtex
@inproceedings{rahman2026detecting,
  title     = {Detecting Hidden {ML} Training With Zero-Overhead Telemetry},
  author    = {Rahman, Robi and Tajdari, Sabiha},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  note      = {arXiv:2606.19262}
}
```
