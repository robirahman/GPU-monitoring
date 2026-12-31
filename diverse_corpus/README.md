# Diverse corpus: 61 new programs for one GPU

**Status, 31 December 2026: written and tested on a CPU at tiny sizes. Nothing has run on a GPU yet.**
If you're starting a session on a GPU machine, this is the next thing to run.

## Why this comes first

What we know about spotting training on one H200, at a 1% false alarm rate:

| Finding | Evidence |
|---|---|
| A retrained detector catches 95% of training by programs it knows, but **10%** by programs it has never seen | [Retrained detector](../detectors/single_gpu_2026-12-31/README.md) |
| It learned from only 4 training programs. That 10% is almost all BERT; MLP, Qwen and ResNet are at 0–2% | Same |
| **Learning from more programs helps, on both sides.** Going from 1 to 3 training programs raised the share caught from 24% to 44%. Going from 1 to 6 other programs raised it from 17% to 44% | `early_evidence.py`. Small and noisy, and easier than the 10% test, because each score faces only two harmless programs |
| One harmless program can ruin the threshold. CuPy Monte Carlo looks just like training and used up nearly all the allowed false alarms | [Retrained detector](../detectors/single_gpu_2026-12-31/README.md) |
| Short clips teach the wrong thing. The older H200 clips last 23–66 s, so the detector learned what starting up looks like | [H200 test](../docs/h200_unseen_2026-12-31/README.md) |
| Scaling readings to each GPU's limits didn't help, and neither did adding the older recordings | [Retrained detector](../detectors/single_gpu_2026-12-31/README.md) |
| The old test programs have been looked at twice, so a new claim needs new ones | [H200 test](../docs/h200_unseen_2026-12-31/README.md) |

So this set has many programs rather than many repeats, as many harmless ones as training ones, 8-minute recordings, and its own reserved test programs.
It is also cheap: one GPU for about 28 hours, compared with $5,500 for the [multi-server list](../docs/new_workloads_2026-12-26/README.md).
Run this first, because it shows whether variety is worth paying for.

## What to run

**Ask before renting anything or running longer than planned.** At $3.60–5.30 an hour for one H200 (December 2026 listings, not quotes), expect about **$110–160**, including set-up.
No spending had been approved when this was written.

**1. Get a machine.** One H200, 64 GB or more of host memory, and 100 GB of disk. Use an H200 so the recordings can be combined with the earlier ones.
Another NVIDIA GPU works, but then the results stand alone, and with less than about 100 GB of memory some large settings need shrinking.

**2. Install.** Git LFS is required, or the recordings won't be saved properly.

```bash
git lfs install && GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/robirahman/GPU-monitoring.git && cd GPU-monitoring
```

```bash
git lfs pull --include "detectors/single_gpu_2026-12-31/*"
```

```bash
uv venv --python 3.12 venv-diverse && uv pip install --python venv-diverse/bin/python --index-strategy unsafe-best-match -r diverse_corpus/requirements.txt
```

```bash
uv venv --python 3.12 venv-diverse-jax && uv pip install --python venv-diverse-jax/bin/python -r diverse_corpus/requirements_jax.txt
```

```bash
venv-diverse/bin/python -m pytest -q tests/test_diverse_corpus.py
```

**3. Try every program for 40 seconds at its largest setting** (about an hour). The sizes were worked out on paper, so expect to fix some.

```bash
venv-diverse/bin/python -m diverse_corpus.run smoke
```

Read the table it prints:
- *Out of memory:* lower the third number in that program's `s(a, b, c, tiny)` calls.
- *GPU was idle, or under about 20% busy:* raise the sizes, unless it's meant to be light (`dqn`, `notebook`, `listen`, `watch`, `adscore`, `graph`, `diskfed`, `copies`, `federated`).
- *Took far longer than 40 s:* one piece of work is too big, so lower the sizes.

Fix, rerun with `--only "name|name"`, then **commit the sizes before recording. Don't change a program after that.**

**4. Record** (about 27 hours: 61 programs × 3 settings × 8 minutes). It skips finished runs, so it can be restarted, and it stops after five failures in a row.

```bash
nohup venv-diverse/bin/python -m diverse_corpus.run record > record.log 2>&1 &
```

With several GPUs, start one copy per GPU: `--gpu 0 --share 1/4`, `--gpu 1 --share 2/4`, and so on. Check on it with:

```bash
venv-diverse/bin/python -m diverse_corpus.run status
```

**5. Save every few hours.** Rented machines disappear.

```bash
git add diverse_corpus/recordings && git commit -m "Diverse corpus recordings" && git push
```

**6. Shut the machine down.** The analysis takes a few minutes and needs no GPU.

**7. Measure.** `compare` uses the development programs only, so run it as often as you like (add `--partial` for an early look).

```bash
venv-diverse/bin/python -m diverse_corpus.evaluate compare
```

```bash
venv-diverse/bin/python -m diverse_corpus.evaluate freeze
```

Commit and push `diverse_corpus/results/`. Then run the test. It works once, and refuses to start until the frozen detector is pushed.

```bash
venv-diverse/bin/python -m diverse_corpus.evaluate test
```

## What the result should decide

These were set before recording. All refer to unseen development programs at a 1% false alarm rate, where the current figure is 10%.

- **Still rising** (the largest step in the learning curve adds 5 points or more): write more programs of the kind that helps, training or other, before trying anything else.
- **Flat and under 50%:** more programs like these won't solve it. Work on the method instead: longer windows, faster sampling, or other sensors.
- **50% or more:** go ahead with the multi-server pilot, and use the same design there.
- **Look at `false_alarms` in `results/compare.json`** whatever happens. If one or two programs cause most of them, write more programs like those.

With 10 reserved training programs the final test is rough: expect a margin of about 15–30 points either way.

## Rules

- **Don't open, plot, tune on or train on `recordings/test/`.** Only `evaluate.py test` reads it.
- `split.json` was drawn at random by group and must not change. It was redrawn once, before any recording existed, because the first grouping put five grid simulations on the same side.
- Keep recordings out of `data/`. Every older training script reads all of it.
- Don't use this set to change the [frozen multi-server detectors](../detectors/pilot_2026-12-30/README.md).
- EfficientNet, OLMo, Pythia, Bark, DiT, OpenMM and RAPIDS stay reserved for the H200 campaign. No program here is based on them.
- W04 on the multi-server list has no program. Leave it that way unless the project's owner asks for it.

## How it works

- **A program** makes its own data and downloads nothing. It says what it is doing about once a second, so every window is labelled by what really ran. Loading doesn't count as work.
- **Three settings** change size and behaviour in the same way for all kinds of program, so pauses or memory use alone don't give training away: `a` is small and steady; `b` is medium and saves to disk every minute or so;
  `c` is large, takes a pool of memory at the start, and waits for the host now and then.
- **Pairs** make the question sharper. Some harmless programs do almost the same work as a training one: `trialrun` is `evolution` with the weight change thrown away, `sensitivity` is `private` without the update, and `attack` runs a model backwards but learns nothing.
  Relatives are always held out together.
- **Synthetic data and small home-made models** are the main limit. A good score here is not proof that it works on real jobs.

| File | What it is |
|---|---|
| `train.py`, `infer.py`, `nonml.py`, `jaxed.py` | The programs |
| `harness.py` | Runs a program for a fixed time and logs its work |
| `programs.py`, `split.json` | The list, the relatives, and the split |
| `run.py`, `evaluate.py` | Recording and measuring |
| `early_evidence.py` | The check behind the third finding |

## The programs

<!-- generated by: python -m diverse_corpus.programs --readme -->

**Training: 30 programs, 10 reserved for the test**

| Program | Side | What it does |
|---|---|---|
| `gan` | dev | Generator and discriminator updated in turn |
| `vae` | test | Convolutional variational autoencoder |
| `unet` | dev | U-Net that labels every pixel of large images, with an evaluation every minute |
| `detector` | dev | Object detector with box and class losses at three scales |
| `video` | dev | 3D convolutions over short video clips |
| `superres` | dev | Image enlarging network that keeps full resolution throughout |
| `mae` | dev | Masked autoencoder: hide three quarters of an image and rebuild it |
| `byol` | test | Two distorted views of each image, with a slowly copied teacher network |
| `distill` | test | A small network learns to copy a large frozen one |
| `diskfed` | test | Images read from disk and unpacked by the CPU, so the GPU often waits |
| `lstm` | dev | Recurrent language model that carries its memory from one chunk to the next |
| `forecast` | test | Dilated convolutions that predict the next values of many sensors |
| `speech` | dev | Speech recognition with clips of different lengths and the CTC loss |
| `translate` | test | Encoder-decoder translation model with sentences of different lengths |
| `word2vec` | test | Word vectors from word pairs: huge table, almost no arithmetic |
| `recommend` | dev | Click prediction with large lookup tables |
| `graph` | test | Graph network with neighbours picked by the CPU, so it comes in bursts |
| `points` | dev | Point clouds: find each point's neighbours, then learn from them |
| `ensemble` | dev | Hundreds of small networks trained at once, as in a settings search |
| `fourier` | test | Fourier neural operator that learns to solve heat flow; mostly FFTs |
| `flow` | dev | Normalizing flow: learns a probability distribution through invertible steps |
| `physics` | dev | Learns the solution of a wave equation from its derivatives |
| `gaussian` | dev | Gaussian process: learns three numbers using very large matrix factorizations |
| `ppo` | dev | Learns to balance poles; the simulation and the learning share the GPU |
| `dqn` | dev | Game-playing agent with a CPU simulator, so the GPU is mostly idle |
| `evolution` | dev | Changes the weights by trial and error, with no backward pass at all |
| `federated` | dev | Many clients take turns: load weights from the host, learn a little, average on the CPU |
| `private` | dev | Privacy-preserving learning: a separate gradient for every example |
| `mixer` | test | Trains an image network made only of dense layers, compiled as one step (JAX) |
| `orbit` | dev | Trains a network that describes motion, by running a simulation through it and back (JAX) |

**Running a model, not training: 12 programs, 5 reserved for the test**

| Program | Side | What it does |
|---|---|---|
| `diffuse` | dev | Image generation: a U-Net removes noise step by step, twice per step for guidance |
| `beam` | test | Translation that keeps several candidate sentences and grows them word by word |
| `watch` | dev | Object detection on camera frames that arrive at a steady rate |
| `adscore` | dev | Recommender answering requests that come in waves |
| `wholegraph` | test | Graph network run over every node of a large graph at once |
| `attack` | test | Changes images to fool a frozen model: forward and backward, but no learning |
| `sensitivity` | dev | The privacy trainer's separate gradients, used only to measure each weight's importance |
| `trialrun` | dev | The evolution trainer's exact work with the weight change thrown away |
| `uncertainty` | test | Runs every batch many times with random parts switched off, to see how much answers vary |
| `enlarge` | dev | Upscales very large pictures tile by tile and copies the result back |
| `listen` | dev | Many live audio streams through a recurrent network: small, constant work |
| `mixerserve` | test | The same network answering batches of requests (JAX) |

**No model at all: 19 programs, 6 reserved for the test**

| Program | Side | What it does |
|---|---|---|
| `options` | dev | CuPy: prices options from millions of random price paths |
| `transport` | dev | Follows particles as they scatter through shielding until they are absorbed |
| `magnets` | dev | Ising model of a magnet: flips spins in a checkerboard pattern |
| `fluid` | dev | CuPy: lattice Boltzmann flow around a cylinder |
| `seismic` | test | Sound waves through rock in 3D, writing a snapshot now and then |
| `heat` | dev | Solves a sparse system with conjugate gradients, in double precision |
| `factorize` | dev | Large matrix factorizations and solves, as in engineering codes |
| `eigen` | dev | Finds the largest eigenvalues of a big matrix by repeated multiplication |
| `burnin` | dev | Stress test: matrix multiplication at full power, then a memory check, over and over |
| `weather` | dev | Ensemble Kalman filter: many forecasts at once, corrected together by new observations |
| `tomography` | dev | Rebuilds a scan: project forward, compare, project back, correct. Shaped just like training |
| `optics` | test | Recovers a lens shape from pictures by going back and forth with FFTs |
| `raymarch` | dev | Draws a 3D scene by stepping along a ray for every pixel |
| `photos` | test | Photo pipeline: load, resize, blur, sharpen, fix colours, send back |
| `align` | dev | Compares DNA strands letter by letter along diagonals |
| `search` | test | Finds the nearest vectors in a large collection for bursts of queries |
| `copies` | dev | Moves large files between disk, host memory and the GPU, checking each one |
| `notebook` | test | Someone working by hand: a short burst of something, then a long pause to think |
| `reactor` | test | Two chemicals spreading and reacting on a grid, compiled into one long loop (JAX) |

<!-- end -->
