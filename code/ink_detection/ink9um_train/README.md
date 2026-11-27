# ink9um_train

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

Retrains the official 9 µm ink model (ScrollPrize/villa recipe `aligned21_hybrid_3d2d` at commit 542c6dea, the recipe
of `scrollprize/ink_9um`) on its own corpus plus every other usable labelled object. The official trainer, 9 µm
preparer and label cleaning run unchanged. This folder builds the data, writes the training configuration, installs
the augmentation and scores checkpoints.

## Production model (checkpoint 2026-10-02)

**What to run on a sheet** (as decided on 2026-10-11; D1 and E came later: [`../../../models/README.md`](../../../models/README.md)).
The models are in the release's `models/` folder: A in `A_ink9um_all1-w256/` (the 3-view greedy average in its
`checkpoints/`), C in `C_ink9um_all1-w256-pt1/`, D in `D_ink9um_all1-r3d50/`.

| Pipeline | Model | Views (each forward and depth-reversed) | Passes | Ink found at FPR 0.5 % | True FDR at nominal 1 % |
|---|---|---|---|---|---|
| **A** (default) | checkpoint 35k (`A_ckpt_035000.pth`) | plain, 180° turn | 2 | 0.323 ± 0.029 | 4.7 % |
| greedy average (3 views) | weight average of 20k + 30k + 35k (`checkpoints/greedy_avg_20k-30k-35k.pth`) | plain, in-plane ×0.7, 180° turn | 3 | 0.336 ± 0.029 | 5.3 % |
| **C** (2026-10-05) | the same recipe started from a pretrained model (`../ink256_pretraining`); weight average of 20k + 25k + 30k (`C_pt1_avg_20k-30k.pth`) | 180° turn, vertical flip | 2 | 0.363 ± 0.029 | 3.0 % |
| **D** (2026-10-11) | the PHerc. 1667 network (ResNet3D-50 + 2-D U-Net, Kinetics start) on the same data and schedule (`all1-r3d50`); weight average of 5k + 20k + 25k (`D_greedy_5k-20k-25k.pth`); needs the r3d hook, `INK9UM_ARCH=r3d50` | plain, depth ×1.25 with in-plane ×0.8, 180° turn | 3 | 0.381 ± 0.034 | 9.1 % |

Approach B of the pipeline is the 128-px model `ink9um_all1-p128/ckpt_035000.pth` (`experiments/all1_refit/README.md`).

**Cool-downs (2026-10-24, never selected).**
- C's and D's runs were stopped mid-cosine, at 82 % and 69 % of the peak learning rate.
- Each was resumed exactly from its last complete state, and the rate decayed by 1 − √ to 0 over 3,000 steps (Hägele et al. 2024).
- C ran 30k → 33k, D 40k → 43k, on an A100, with `INK9UM_COOLDOWN` in `src/ink9um_train/train.py`.
- The release keeps their weights: `cooldown_033000.pth` in C's `checkpoints/`, `cooldown_043000.pth` in D's.
- The pipelines above are unchanged.

C is the only pipeline adopted from the pretraining run (2026-10-06). It scores highest on the 8-item mean.
Counted in ink area it is level with A: 117.7 vs 118.6 mm² of 255. Its label-free cut is the cleanest (95 % precision
against A's 91 %). Comparison: `../ink256_pretraining/docs/RESULTS.md`.

D finds the most ink at the strict end: +0.058 ± 0.024 over A and +0.018 ± 0.021 over C, paired. Over the whole range
it ranks a little worse (AUC 0.896 vs 0.905 / 0.903), and its label-free cut is the least reliable. Its greedy average
was chosen on the eight items; its planned averages tie A's (`experiments/all1_r3d50/README.md`).

- A pipeline is the mean of its views' pooled forward / reversed ranks.
- The cut is label-free: the depth-reversed reading is the decoy, at nominal FDR 1 %.

**Automatic labels, per pipeline (a tool, not a guarantee).** `ink_detection_iteration` can add automatic labels where
a model is almost certain. Ink: the probability (the mean of the pipeline's forward views) smoothed 0.05 mm, at or
above a threshold. No ink: the maximum within ± 0.27 mm, at or below a threshold. They are pointers that save drawing
on the easiest pixels; they sit next to the drawn labels and are reviewed with them.

The numbers below are measured on labelled items held out from every model, 255 mm² of ink in all. The six ESRF items
are Fragment 6 and the three official regions, two of them also as survey renders; Paris 4 w02 is fine and Diamond.
Prize sheets hold less ink and come from other scans, so their purity will be lower.
- "Wrong" is a mark on the other class.
- Wrong ink marks are either fringe (within 0.1 mm of a labelled stroke: its edge, partly the hand-traced label's own
  edge) or real errors (farther away).
- Green = automatic ink; orange = very likely, shown on the panels, never a label; red = automatic no ink.

| Pipeline | Green (ink) | Orange (shown) | Red (no ink) | Ink, six items: found / wrong, of it real errors | Ink, Paris 4: found / wrong, of it real errors | No ink, six items / Paris 4: found / wrong | Status |
|---|---|---|---|---|---|---|---|
| **A** | smoothed ≥ 0.75 | ≥ 0.6 | max ± 0.27 mm ≤ 0.28 | 11.45 / 0.41 mm² (3.5 %), 0.10 mm² (0.80 %) | 58.4 / 0.44 mm² (0.7 %), 0.17 mm² (0.29 %) | 83.3 / 0.26 mm²; 147.5 / 0.19 mm² | **production** (`config/iteration.yaml`, `compare.certain`; default `auto: no-ink`); unchanged |
| **B** (pipeline B above; not approach B of `ink_detection_iteration`, which is `ink9um_all1-p128/ckpt_035000.pth`) | – | – | – | – | – | – | no labels of its own; the labels come from A |
| **C** | smoothed ≥ **0.765** | ≥ **0.665** | max ± 0.27 mm ≤ **0.27** | 11.53 / 0.46 mm² (3.8 %), 0.09 mm² (0.76 %) | 51.6 / 0.33 mm² (0.6 %), 0.12 mm² (0.24 %) | 54.5 / 0.001 mm²; 110.6 / 0.008 mm² | shown as approach C in `ink_detection_iteration`'s iteration-0 grid (frozen; its own rules); A's labels unchanged |
| **D** | smoothed ≥ **0.75** | ≥ **0.615** | max ± 0.27 mm ≤ **0.26** | see note | see note | see note | shown as approach D in the iteration-0 grid (frozen; its own rules); not a label source |

**D's thresholds** came from its own evaluation (C's rule, 0.1 mm fringe), on the sentinel's scored pixels rather than
the label study's, so its numbers sit beside A's and C's measured on those same pixels
(`experiments/all1_r3d50/README.md`):
- **Green:** on the two survey renders it finds 11.8 % of the ink with no wrong mark (A: 22.5 %, 1.55 %); on Paris 4
  w02, 39.1 % against 35.1 % at the same purity.
- **Red:** 6.8 % of the no ink, item mean (A: 16.9 %). On the 1667 region, D marks labelled ink as no ink above 0.26.

**How C's thresholds were set** (`ink_detection_iteration/results/label_study/c_ink_practical.py`,
`c_thresholds.py`; report section "Production pipeline C"):
- **Green and orange:** the loosest thresholds at which C's real errors are no larger a share of its marks than A's at
  0.75 and 0.6, on the six ESRF items and on Paris 4. Fringe is allowed: the aim is large confident ink with very
  high accuracy.
  - Green: C finds as much ink as A on the six items (11.53 vs 11.45 mm²) with as few real errors (0.76 vs 0.80 %).
  - Orange: 44 vs 46 % of the ink, with 6.3 vs 6.5 % real errors.
- **Green, held out:** with each scroll left out in turn, the criterion gives 0.765 in four folds out of five (0.785
  with PHerc0814 out). On the held-out scroll C's real errors are about A's (PHerc0139 0.87 vs 0.79 %; PHerc1667 and
  Paris 4 at or below A), except Fragment 6: 1.5 % against A's 0.05 %. Orange's held-out thresholds range 0.64–0.685.
- **Red:** the loosest threshold at which C's no-ink marks are at least as pure as A's on every one of the 8 items.
  - At 0.27 they are almost free of error, all at stroke edges.
  - With PHerc0814 left out the other scrolls allow 0.31, which fails on PHerc0814. PHerc0814 sets A's 0.28 too.

**C at A's thresholds is not the same:**
- **Ink at 0.75:** C's probabilities run higher. It marks 16.4 mm² with 6.1 % wrong, a quarter of it real errors (far
  from strokes, and 4 blobs with no ink).
- **No ink at 0.28:** C marks as much as A (84.4 mm²) with a fifth of the wrong area (0.05 mm²). Two thirds of that
  lies inside three strokes on PHerc0814. At 0.27 it is gone.

**Trade-off:**
- **No ink:** C at 0.27 is far purer than A, with less coverage (65–75 % of A's area). For the default `auto: no-ink`,
  which caps the automatic no ink at 3 × the ink drawn, purity matters more than coverage.
- **Ink:** C at 0.765 matches A on the six ESRF items (the same area, the same real-error rate). On Paris 4 it marks
  12 % less, with fewer real errors.

**How it was chosen:**
- **Two training iterations on the same recipe** (official `aligned21_hybrid_3d2d`, 9.6 µm):
  - phase 1 compared a 128-px and a 256-px window with a validation object and tests held out
    (`experiments/prod1_w256/README.md`);
  - phase 2 retrained both windows on every usable label except a small sentinel (`experiments/all1_refit/README.md`).
    The 256-px run was scored at 25k and resumed to 40k; the 128-px run was scored at 40k and resumed to 60k.
- **Training data (phase 2):**
  - the official ink_9um corpus;
  - PHerc0841 ×3, 0009B and 0500P2;
  - Fragments 1–5;
  - 10 official coarse renders;
  - 11 Diamond 7.91 µm renders.
- **Held out, never trained (the sentinel):**
  - the three official scroll regions (fine, and the coarse renders of two);
  - Fragment 6;
  - Paris 4 w02, fine and Diamond.

  Eight items, ~9 cm².
- **Metric:** ink found at FPR 0.5 %, the share of the labelled ink above the threshold that marks 0.5 % of the
  no-ink pixels as ink, with a paired block bootstrap. Also AUC, AP, the decoy cut's true FDR, and false ink next to
  strokes.
- **Decision:**
  - 276 pipelines were ranked (35 candidate models × 5 view sets, ensembles of the two windows, extra views).
  - Everything from 2 to 6 passes was within noise of the best (0.339, an ensemble of both windows, 6 passes).
  - A is the quickest pipeline within one paired SE of the best (the one-standard-error rule). B is the best single
    model, +0.013 over A, within noise.
  - The 256-px window beat the 128-px one (best 128-px model 0.288).
  - On the six items shared with phase 1, B scores 0.283 and A 0.258. Phase 1's models scored 0.242 / 0.244, and the
    official early averages 0.210 / 0.231.
- **Caveats:**
  - the choices were made on the sentinel, so the numbers are somewhat optimistic;
  - the nominal 1 % cut runs at 0–13 % true FDR depending on the scroll.

Details: `experiments/all1_refit/README.md` (§4 models, §5.2 pipelines, figures in `experiments/all1_refit/figures/`).

## Data layouts

- **`r1`** (2026-09-29): the run documented in the sections below, up to "Results (r1)".
  - Corpus: the official corpus, plus 0841 ×3, 0009B, 0500P2 and Fragments 1–5.
  - Validation: Fragment 6.
  - Its evaluation records: `supplementary/records/official_ink_9um/` of the release.
- **`prod1`** (2026-10-01), phase 1: see "Production run (prod1)" below; with a 256-px window, `prod1-w256`
  (`experiments/prod1_w256/README.md`).
  - Corpus: r1's corpus plus the official coarse (survey-scan) renders of the labelled surfaces, and the Diamond
    7.91 µm renders where they pass their check.
  - PHerc0500P2 moves to validation, for selection.
  - Held out: Fragment 6, the official regions, and test blocks of 0009B and 0841.
- **`all1`** (2026-10-02), phase 2, the production models: see "All-data refit (all1)" below.
  - `all1-r3d50` (2026-10-11): the PHerc. 1667 ResNet3D-50 network trained on the same data and schedule as
    all1-w256 (`prod config|train --arch r3d50`, `src/ink9um_train/r3d.py`; `experiments/all1_r3d50/README.md`).

## Ours vs official

| | Official `ink_9um` | Here |
|---|---|---|
| Training data | 29 representations of 0139, 1667, Paris4, 0814: 119.0 cm² supervised, 32.9 cm² ink | the same 29, plus 5 S3 segments (0841 ×3, 0009B, 0500P2: 8.2 / 1.9 cm²) and Fragments 1–5 (23.0 / 3.3 cm²) = **150.2 cm² supervised, 38.1 cm² ink** |
| Validation | online, on the validation-mask regions of pherc0139-w016, pherc0814-46527, pherc1667-w029 | **Fragment 6 only** (PHerc0051, 3.9 / 0.45 cm²), never trained on. The three official regions (0.66 cm², outside those segments' supervision) are not trained on; they are scored as scroll surfaces held out from both runs |
| Batch of 64 | 0139 29, 1667 22, Paris4 11, 0814 2 | 22, 16, 8, 2 (the official ratio on 48) + fragments 8, 0841 4, 0009B 2, 0500P2 2 |
| Steps | 78,125 | 104,167 = 78,125 × 64/48: the official corpus gets the samples it got officially |
| Augmentation | preset `default` | `default` + free in-plane rotation and 0.85–1.0 scale, without the image inversion and the blank-rectangle cutout |
| Loader workers | 12 | 32 |
| Everything else | `vesuvius_unet_3d_stem_2d`; 17 of 21 slices (±2 jitter), 128 × 128; robust-MAD normalisation 1–99 %; BCE (label smoothing 0.5) + Dice; SGD lr 0.01, weight decay 3e-5, cosine after 1,000 warm-up steps; grad clip 1; fp16; seed 42 | identical |

Where the data come from (`src/ink9um_train/sources.py` has every path and why):

- **Official corpus:** labels as published in the HF bucket `scrollprize/datasets/ink_9um`. Volumes are built as its
  README says: 24 aligned cases with the official preparer from the 2.399 µm S3 renders, and 5 native 9.362 µm
  PHerc0139 renders.
- **S3 segments:** the official renders (level 2, through the official preparer) and the official S3 ink labels of
  2026-09-18, pooled onto the same grid by the official label policy. Their `validation.zarr` covers most of the
  canvas and contains the supervision; it is not a held-out split and is not used.
- **Fragments 1–6:** infrared-traced labels on 3.24 µm scans (official data of the Vesuvius Challenge data server),
  resampled to
  9.6 µm and 21 slices.
- **Depth order:** every added item faces the official convention. In `ink9um orient`, the official models score
  AUC 0.62–0.89 with slices as stored and ~0.5 reversed.
- **Not used:**
  - MAN5: its label canvas offset is unpublished.
  - P343p and 500p2a: 65 layers at 2.215 µm are shallower than the 201.6 µm the recipe reads, and P343p's labels are
    ink-only.

## Augmentation

The changes to the official graph (`src/ink9um_train/augment.py`):

- **Rotation:** a free in-plane rotation (p 0.5). The flattened prize sheets come at any angle.
- **Scale:** 0.85–1.0 (p 0.3). It shows the papyrus up to 1.18× larger, which covers the 8.64 µm scans, and never
  samples past the patch.
- **No inversion:** it shows ink with the opposite polarity under an unchanged label. The official gamma from the
  bright end is monotone and stays.
- **No blank-rectangle cutout:** it keeps erased pixels in the loss.

**It runs on the GPU** (`augment.py`):
- **Data workers:** they only read the crops (`fast_io.py`, direct zarr chunk reads). They send the image as uint8 with
  its normalisation constants, plus the label and supervision crops as depth-slab maxima.
- **Before each forward pass,** the batch is normalised and augmented on the GPU: whole batches, per-sample parameters,
  float32, autocast and TF32 off.
- **Fidelity to the official transforms:**
  - Every transform is checked against the official one at the same parameters (`tests/test_augment.py`).
  - On 200 real training patches the GPU normalisation equals the official CPU one bit for bit, and the labels
    match exactly.
  - The random streams differ from a CPU run's, so the augmentation matches in distribution.
- **prod1 and r1** ran the same graph on CPU data workers (git `ed95ff7`).

## Machine and time

Measured on one RTX 4090, 64 CPUs, 257 GB RAM:

| Step | Time | Disk |
|---|---|---|
| `setup.sh` (environment, official checkpoints) | ~2 min | 22 GB (environment 9.5, uv cache 12) |
| `download.sh`: official labels / official volumes / S3 segments / fragments | 8 / 17 / 1 / 6 min | 1.5 / 42 / 1.4 / 0.5 GB |
| patch index (first run only, then shared) | 11 min | 0.12 GB |
| training, 104,167 steps at 5.2–5.6 steps/s | ~5.5 h | 0.28 GB per checkpoint, ~6 GB per run |
| `evaluate --run`, all checkpoints on Fragment 6 | ~10 min | |

- **CPUs:** few needed. The data workers only read crops, since the augmentation runs on the GPU. At 256 px, 22 workers use 0.8 of a core in total. The times above were measured with CPU augmentation: 32 workers at ~1.1 CPU each.
- **Speed ceiling:** the official loop checks the loss for NaN every step, which stops the GPU each time.
- **GPU memory:** 7.5 GB, so a 24 GB GPU is enough.
- **Disk:** ~100 GB.
- **Drivers:** drivers older than 580 get the same torch version built for CUDA 12.6.

**Downloads:**
- **S3 label arrays:** by s5cmd. Each folder is listed, fetched as whole objects in parallel and size-checked; a
  sharded Zarr read over HTTP would cost one request per inner chunk.
- **Official labels and fragments:** from Hugging Face by hf_xet. The labels' 381k files are 13.5k distinct
  contents, each fetched once.
- **Official renders:** read in place by the official preparer.

**`NUMPY_MADVISE_HUGEPAGE=0`** (set by `setup.sh`): otherwise numpy asks for transparent huge pages on every large
array. On a host with fragmented memory, each such page fault stalls in direct compaction; we measured 109 s of
system time to fill one 280 MB array.

## Run

From the computer that holds the code:

```bash
bash scripts/deploy.sh root@<host> <port>            # -> /workspace/vesuvius/ink_detection/ink9um_train
```

On the GPU machine:

```bash
cd /workspace/vesuvius/ink_detection/ink9um_train
HF_TOKEN=<read token> bash scripts/setup.sh          # environment, official checkpoints, doctor + tests
source scripts/env.sh
bash scripts/download.sh                             # builds $INK9UM_DATA (resumable), checks every item
ink9um orient                                        # fails unless every added item faces the official depth order
ink9um status                                        # supervised / ink area per group; any problem found
ink9um evaluate --official                           # the baseline: official ink_9um on Fragment 6
ink9um train --run smoke --iterations 200 --smoke    # a short end-to-end check with the trainer's benchmark
ink9um train --run r1                                # the full run
ink9um evaluate --run r1                             # every checkpoint on Fragment 6
ink9um evaluate --on official-validation --official --checkpoint $INK9UM_RUNS/r1/ckpt_100000.pth ...
                                                     # scroll regions held out from both runs (read by archive)
```

- **Integrity:** `ink9um train` refuses to start unless every item is built and passes its checks: volume and label
  shapes, the render each official volume comes from, one validation object.
- **Long runs:** detach with `setsid nohup ink9um train --run r1 > $INK9UM_LOGS/r1.log 2>&1 < /dev/null &`.
  Continue an interrupted one with `ink9um train --run r1 --resume $INK9UM_RUNS/r1/ckpt_<step>.pth`.

## Outputs

- **`$INK9UM_RUNS/<run>/`:**
  - `train_config.json` (official format, embedded in every checkpoint);
  - `ink9um_run.json` (villa commit, augmentation, quotas, the data manifest);
  - the official trainer's `ckpt_<step>.pth` every 5,000 steps and at the last step, `best_val_balanced_accuracy.pth`,
    `validation_metrics.jsonl` (online validation on Fragment 6) and previews.
- **`$INK9UM_RUNS/eval/<name>/eval.json`:** AUC, AP, best F0.5 and FP@R50 on Fragment 6, per checkpoint and depth
  direction, over the whole fragment and each half (`eval/official-validation/`: the scroll regions, per segment and
  pooled).
  - The run's last checkpoint gives the main number.
  - To pick another checkpoint, choose on one half and report on the other.
  - The trainer's `best_*.pth` is chosen on Fragment 6 itself, so its score there is optimistic.
- **`$INK9UM_DATA/`:** the built data, `manifest.json`, `orientation.json` and the shared `patch_cache.json`.
## Results (r1)

r1 took 5 h 39 min on one RTX 4090: `ckpt_100000.pth` (latest) and `ckpt_095000.pth` (best by AP on half A). Its
evaluation records: `supplementary/records/official_ink_9um/` of the release.

**Fragment 6** (held out; whole fragment, slices as stored; chance AP = ink share = 0.115):

| Model | AUC | AP | F0.5 | FP@R50 |
|---|---|---|---|---|
| official `ink_9um` seed 42 | 0.746 | 0.357 | 0.415 | 0.150 |
| official `ink_9um` seed 43 | 0.768 | 0.442 | 0.517 | 0.084 |
| **r1 latest (step 100,000)** | **0.918** | **0.714** | **0.722** | **0.016** |
| r1 best (step 95,000), half B only (unbiased; the seeds there: AUC 0.721 / 0.744) | 0.918 | 0.729 | 0.723 | 0.018 |

Most of that lead comes from Fragments 1–5 in training: the official models never saw a fragment.

**Scroll regions held out from both runs.** These are the official online-validation regions of pherc0139-w016,
pherc0814-46527 and pherc1667-w029: 0.66 cm², ink share 0.263, pooled, slices as stored.

| Model | AUC | AP | F0.5 | FP@R50 |
|---|---|---|---|---|
| official `ink_9um` seed 42 | 0.849 | 0.743 | 0.726 | 0.043 |
| official `ink_9um` seed 43 | 0.913 | 0.808 | 0.775 | 0.028 |
| r1 latest | 0.911 | 0.794 | 0.759 | 0.033 |
| r1 best | 0.913 | 0.798 | 0.759 | 0.031 |

- On scroll surfaces r1 is on par with the official model, within its two seeds' range; the seeds differ by 0.065
  AUC here.
- These regions are unseen parts of segments both runs trained on, not a new scroll.

**Curve:**
- Fragment 6 AUC rose from 0.80 at 5k steps to 0.92 at 30k, then stayed at 0.90–0.92.
- AP rose from 0.44 to 0.69 at 30k and reached 0.71–0.72 over the last 20k steps, at a low learning rate.
- Longer training is not expected to help.

## Code

| Path | Contents |
|---|---|
| `scripts/` | `setup.sh`, `env.sh`, `env_prod.sh` (the production layout), `deploy.sh`, `download.sh` |
| `configs/recipe.json` | the only overrides of the official recipe: length, loader workers, batch quotas |
| `src/ink9um_train/` | `sources` (what and why), `data` (downloads and builds), `labels` (label policy, official array format), `augment` (the curated graph on the GPU, the workers' raw samples), `fast_io` (exact direct zarr crop reads), `config` (the training JSON), `train` (runs the official trainer: optional stop at a step, compiled network, resume with the sampler continued), `evaluate`, `archive` (model repo), `doctor`, `cli`; production: `production` (layout, coarse renders, splits, registration check), `production_dls` (Diamond 7.91 µm renders), `select_model` (selection after training), `compare` (models of different runs on identical test pixels, with the halo and erased-stroke hallucination probes), `archive_data` (the prepared dataset -> a Hugging Face dataset); the refits: `production_all` (the all1 layout, its split check, the fixed-window average), `sentinel` (both refits scored on the sentinel, the models chosen by the pre-registered rules), `readings` (views, reading combinations, the pipeline ranking, figures), `archive` (also a model folder from a spec, and folder deletion with the stored files purged), `approach_d` (candidate D's views, pipeline and label thresholds); evaluations: `depth_search` (the sentinel's items re-rendered thick and read at 17 depths), `depth_score` (their readings, the viewer's auto-depth rule, realized surfaces, scores) |
| `experiments/` | one folder per training variant of the production layout (`prod1_w256/`, `all1_refit/`, `all1_r3d50/`: what differs, why, how it is judged) and per evaluation (`depth_search/`: A–D across the depth of the surface; `ensemble_labels/`: learned combinations of A–D for the automatic labels; `finetune_on_e/`: A fine-tuned on approach E's automatic labels on an unseen object, Fragment 6) |
| `tests/` | label policy, augmentation, configuration and its data gate, scores and resampling, the S3 download, the archive's checkpoint choice and guards, the production pieces (`test_production.py`), depth_search's auto-depth rule, resampling and label counts (`test_depth_search.py`) (`python -m pytest tests`) |

## Production run (prod1)

**Purpose.** One run, used in production. It reads the prize scrolls' survey scans: coarse whole-scroll scans at
8.64 µm / 116 keV and 9.36 µm / 113 keV.

**Recipe and augmentation.** r1's, unchanged: the official recipe with free rotation and scale 0.85–1.0, no inversion,
no cutout.

**Data.** The model's working pitch stays 9.6 µm for the fine scans (4× block mean). The coarse renders keep their
native 8.64 / 9.36 µm, the pixels the prize scrolls are read in, and the Diamond renders their native 7.91 µm.
Resolution variety comes from the official low-resolution and blur augmentation and the scale augmentation.

| | r1 | prod1 |
|---|---|---|
| Official corpus (29 representations) | train | train; the aligned w028 and native w044 (one surface) share one physical key |
| 0841 ×3, 0009B fine | train | train, minus a ~30 % test block and a 2 mm gap each |
| 0500P2 fine | train | **validation** (selection set), with its coarse render |
| Fragments 1–5 / Fragment 6 | train / validation | train / **test** |
| Coarse renders of labelled surfaces (0009B 8.64 µm; 0841 ×3, 0814, 0139 w016/w017/w029/w043 9.36 µm) | — | **train** where accepted, as representations of the fine surfaces; test blocks and official regions removed with a 2 mm gap |
| Diamond 7.91 µm renders of the labelled Paris 4 / 1667 surfaces | — | **train** where accepted (gates below) and the ink is clearly visible (model-check AUC ≥ 0.75); at most 8 of 64 patches per batch: over the cap, the items with the least labelled area stay out (`production_dls.in_training`) |
| Same-papyrus guard | — | supervision that traces a held-out area again (another segment of the same sheet) is removed |
| Batch quotas (64) | 0139 22, 1667 16, Paris4 8, 0814 2, fragments 8, 0841 4, 0009B 2, 0500P2 2 | 0139 20, 1667 14, Paris4 7, 0814 2, fragments 6, 0841 7, 0009B 8; a surface's quota is split over its fine / coarse / Diamond representations |
| Schedule, checkpoints | 104,167 steps, every 5,000 | the same cosine schedule, stopped at 40,000; a checkpoint and online validation every 5,000 |
| Choice of model | last / best on Fragment 6 | `ink9um prod select`: checkpoints and weight averages, plain and 4-pass, on 0500P2's coarse render |

**Held out**, recorded in `splits.json`:
- **Validation:** PHerc0500P2, fine and coarse. The trainer's online validation, and the selection after training.
- **Test, never used for a choice:**
  - Fragment 6;
  - the official regions of 0139-w016, 0814-46527, 1667-w029, on the fine items as in the official run, and as coarse
    versions;
  - the 0009B and 0841 blocks, fine and coarse.
- **Excluded:** PHerc0343P. Its infrared label canvas did not register to the S3 render by scale, shift, flips or
  rotations (phase-correlation peaks at noise level), so it would need non-rigid registration.

**Leakage guards** (`production.py`):
- **Gap.** Every held-out area loses a 2 mm band around it from training labels. A freely rotated 128-px window
  reaches 1.74 mm from its supervised pixel.
- **Same-papyrus guard** (`carve_same_papyrus`). Overlapping segments of one scroll can trace the same sheet twice.
  - Each held-out area (block + gap, region + 2 mm) is compared with the other segments' supervised pixels through the
    official meshes, in each scan volume's frame.
  - Pixels within 15 µm, in connected areas ≥ 0.05 mm², leave that segment's labels and its coarse version's.
  - Neighbouring wraps are a different sheet and keep their labels.
  - `guard/guard.json` lists every comparison and every segment it could not compare (another volume).
- **Validation isolation.** 0500P2's items carry a validation mask equal to their supervision, so they give only
  validation patches; its sampling group has no quota.

**Label transfer to the coarse and Diamond grids** (`production.register`). The fine render's surface layer is
mapped onto the coarse one by the pitch / extent scale and the global phase-correlation shift. Then a phase
correlation per 384-px tile measures the remaining shift, and an affine field fitted to those tiles goes into the map.
The Diamond mesh canvases differ from the pitch ratio by up to ~1.3 % per axis, 50–100 px over a surface, which one
shift cannot absorb. The labels (level-2 0–255 means) are sampled through the map, then the official label policy.

**Gates of the coarse and Diamond items.**
- **Build** (`build_coarse`, `production_dls.build_dls`), refused when:
  - the global shift exceeds 24 px or its phase-correlation peak is below 0.02;
  - the tiles' residual after the fit exceeds 3 px (90th percentile), or the field's slope exceeds 3 %;
  - the canvas ratio differs from the pitch ratio by more than 2 % (per axis);
  - an aligned case does not come from the coarse render's segment.
- **Diamond, also refused when:**
  - a canvas pixel is not ~1 voxel along the mesh;
  - more than 2 % of the needed volume chunks are absent;
  - the depth profile correlates < 0.5 with the fine render's.
- **Model check** (`ink9um prod check-registration`, referee r1 step 95k, on check tiles covering ~10 % of the surface):
  - the labels are scored shifted by up to ±18 px; a shift that gains ≥ 0.01 AUC and lies ≥ 2 px away is applied;
  - reversed beating forward by 0.02 AUC reverses the depth order;
  - an item is accepted at AUC ≥ 0.65 with forward ≥ reversed + 0.02;
  - a Diamond item trains only at AUC ≥ 0.75. It takes half of its fine surface's batch share, so a render whose
    labelled ink the referee (which knows these surfaces from the fine scans) barely finds would trade strong
    in-format supervision for ink the 53 keV scan hardly shows.

**Built data (2026-10-01, RTX 3090; ~92 GB).**

| Group | Items | Result |
|---|---|---|
| Official corpus, extras, Fragments 1–5 | 29 + 4 + 5 | as r1, minus test blocks / gaps and the guard's cuts |
| Coarse renders (train) | 9 | all accepted: global shift −5…−9 px, tile residual p90 0–2.2 px, model-check AUC 0.92–0.99, no shift applied, depth order as stored; 5.4 cm² train, 2.1 cm² test |
| Coarse render (validation) | 0500P2 | accepted, AUC 0.947; 2.24 cm² |
| Diamond renders (train) | 6 | 1667 w013 / w018 / w023 / w031, Paris 4 w00 / w09: 34.0 cm²; model-check AUC 0.76–0.87; registration residual p90 ≤ 2.24 px; ≈ 5.5 of 64 patches per batch |
| Diamond renders (excluded) | 8 | 1667 w028 / w029: hold or touch the held-out w029 region (guard); Paris 4 w07: model-check AUC 0.634 < 0.65; Paris 4 w01 / w02 / w03 / w05 / w06: ink visibility below the training floor (AUC 0.67–0.74 < 0.75) |
| Same-papyrus guard | 2 cuts | 0841-w00 −2.77 mm² (traces the other 0841 test bands); 1667-w028 −10.17 mm² (traces the w029 region) |

The model check of the last items ran on check tiles (~10 % of each surface, `production._check_tiles`); items checked
earlier on whole renders whose optimum lay on the ±6 px edge were re-checked over ±18 px (none moved).
Per-item records: `splits.json`.

**Building from the sources:**

```bash
source scripts/env_prod.sh                    # INK9UM_LAYOUT=prod1; data /workspace/ink9um_prod/data, runs .../runs
ink9um prod data                              # official labels + volumes (s5cmd batches), extras, validation,
                                              # fragments, coarse renders, test blocks, same-papyrus guard, Diamond
ink9um prod check-registration                # model check of every coarse / Diamond item (accepts or refuses)
ink9um status                                 # every item must read ready
ink9um prod train --run prod1-smoke --iterations 300 --smoke     # end-to-end check and speed
ink9um prod audit --run prod1-smoke           # no validation draws; every training item sampled; shares as expected
ink9um prod train --run prod1                 # stops at 40k; a checkpoint every 5k
ink9um prod select --run prod1                # the model and its reading; the tests, once
```

`ink9um prod train` refuses a run that already has checkpoints unless `--resume <ckpt>` or `--force`, and writes
`ink9um_run.json` with the splits and the expected patches per batch by representation family (the official sampler's
mass split). The trainer runs as its own process group; once `ckpt_040000.pth` is written and settled, the whole group
(data workers included) is stopped and `stopped at step 40000` is printed, then the command exits.
Options that change speed, not what is trained (experiments/prod1_w256/README.md):
- `--compile` compiles the network in place (`torch.compile` through `nn.Module.compile`): the same parameters,
  state-dict keys and checkpoints, with fp16 deviations as small as eager AMP's own. It gives ×2.17 per GPU step at
  256 px on an RTX 4090. Set `TORCHINDUCTOR_COMPILE_THREADS=1` on a box with little RAM per CPU.
- `--resume <ckpt>` continues model, optimizer, schedule and step. The batch sampler skips the batches already
  trained on, so the patch sequence continues as in an uninterrupted run.

The augmentation always runs on the GPU (Augmentation, above). prod1 ran it on CPU data workers, without `--compile`.

**After training (`select_model.py`).**
1. **Candidates:**
   - every checkpoint, 5k to 40k;
   - uniform weight averages over steps 5k–20k, 10k–30k, 10k–40k and 20k–40k;
   - a greedy average (Wortsman et al. 2022).
2. **Readings:** each candidate plain and with the 4-pass, forward and reversed. The 4-pass is the mean of pooled
   ranks over the render as is, in-plane ×0.7, depth ×1.25 with in-plane ×0.8, and a 180° turn.
3. **Score:** ink found at FPR 0.5 % on 0500P2's coarse render, with a 1 mm block bootstrap (500 draws, the same draws
   for every candidate), on a fixed random sample of up to 3M scored pixels (plus 1M others for the decoy reference).
   The greedy average considers the best 5 single checkpoints.
4. **The choice:** the best candidate. A candidate whose paired difference to the best is within one SE ties with it;
   ties go to the pre-registered default, the 10k–30k average with the 4-pass.
5. **The production cut:** the largest nominal decoy FDR (1, 2, 5, 10 %) whose true FDR on 0500P2 is at most 5 %.
6. **Tests, reported once:** the chosen model with its reading, the official early averages and r1 with the 4-pass, on
   identical pixels.
7. **Kept:**
   - the chosen model, weights only;
   - the last checkpoint complete (`ckpt_040000_full.pth`: model, optimizer, schedule, step), so training can resume
     from it;
   - the best 3 other checkpoints by validation, weights only (model, config, step).

## All-data refit (all1)

The final models: the 128-px and 256-px recipes retrained on almost every label we have, after prod1 / prod1-w256
fixed their choices (results of the two runs:
`experiments/prod1_w256/README.md`). Layout `all1` (`production_all.py`, `scripts/env_all1.sh`). Both refits read the
same data.

**Held out, never trained (the sentinel, ~9 cm²):**
- the three official regions: 0139 w016, 0814 46527, 1667 w029; fine, plus the coarse versions of the first two;
- Fragment 6;
- Paris 4 w02 in every representation (fine and Diamond). Its fine item carries a validation mask over its whole
  supervision, so it is the online validation set. The same-papyrus guard found no other Paris 4 segment tracing its
  papyrus.

**Trains, beyond prod1's training data:**
- PHerc0500P2, fine and coarse, in its own batch group;
- the 0009B and 0841 test blocks: fine labels rebuilt from the official S3 labels; coarse labels re-sampled through
  each item's stored registration;
- every Diamond 7.91 µm render except w02:
  - Paris 4 w01 / w03 / w05 / w06, which prod1 left out at its visibility floor (model-check AUC 0.67–0.74 with r1);
  - Paris 4 w07, after a registration re-check with prod1-w256's model as referee: AUC 0.815 at the stored labels
    (r1: 0.634), best shift (−1, 0), reversed 0.518. A low referee AUC measured the referee, not the labels.

**Not built:** the Diamond renders of 1667 w028 / w029. They were never rendered, and they hold the held-out w029
region.

**Quotas (64):**
- the official groups as prod1: 0139 20, 1667 14, Paris 4 7, 0814 2, fragments 6;
- prod1's added survey scrolls share their 15 with 0500P2: 0841 5, 0009B 6, 0500P2 4.

```bash
source scripts/env_all1.sh                                  # INK9UM_LAYOUT=all1, data /workspace/ink9um_all1/data
ink9um prod all1-data --from-data /workspace/ink9um_prod/data --checkpoint <prod1-w256 chosen.pth>
ink9um prod train --run all1-w256 --patch 256 --compile --stop-at <steps>
ink9um prod average --run all1-w256 --window <first>:<last>  # the fixed window -> runs/<run>/final/chosen.pth
ink9um prod sentinel --name all1 --phase1-maps <prod1-w256 selection/maps> --prod1-selection <prod1 selection.json>
                                                            # both refits on the sentinel; rules -> runs/<run>/final/
ink9um prod readings --name all1                            # extra views of the chosen models; reading combinations
ink9um prod readings --name all1 --pipelines                # every pipeline (models x views) ranked: what to run
ink9um prod readings --name all1 --figures                  # small illustrations of the production pipelines
```

- **`sentinel`** scores every checkpoint, the window averages, the greedy average and the ensemble of the two refits
  on the items neither trained on, with phase 1's protocol. It reuses phase 1's cached maps for the comparison and
  runs no phase-1 model again.
- **`readings`** works from the same cached maps:
  - it infers five more views of the chosen models;
  - `--pipelines` ranks every model × view set and picks the quickest within one paired SE of the best.
- **Rules and results:** `experiments/all1_refit/README.md`.
- **Speed:** every model is inferred once (maps cached), and scoring runs in a worker pool. A later analysis reads the
  cached maps; their zlib decompression is its main cost.

`all1-data` hard-links the prod1 tree (`cp -al`) and writes every change as new files, so prod1's data is never
modified. Each step runs once; `all1.json` at the data root records them. Without `--from-data` it works on a tree
restored from the archive. A refit has no selection set: its model is a uniform average over a window fixed
beforehand, read with the 4-pass.
