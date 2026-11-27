# Training the five models

How A, B, C, D and D1 were made, and the commands that make them again. The code is in `../code/ink_detection/`; each
model's configuration and run record as trained are in `../models/<model>/records/`.

| Package | Makes | Path |
|---|---|---|
| `ink9um_train` | the all1 training data; A, B, D, D1; every held-out score | `../code/ink_detection/ink9um_train/` (CLI `ink9um`) |
| `ink256_pretraining` | C: the masked-reconstruction pretraining `pt1`, then A's recipe from it | `../code/ink_detection/ink256_pretraining/` (CLI `ink256pt`) |
| ScrollPrize/villa `vesuvius` (MIT), commit 542c6deac11a14986c471fdea97525aa030ef075 | the official trainer, inference and recipe `aligned21_hybrid_3d2d` that both packages run | fetched by `ink9um_train/scripts/setup.sh`; the same commit is vendored in `../code/ink_detection_iteration/villa/` |

Machines: Linux x86_64 with an NVIDIA GPU (24 GB or more; 32 GB or more for D and D1 at batch 64), ~100–420 GB of disk.
Tokens are passed as environment variables, never written into a file.

| Run | GPU | Steps | Speed / time |
|---|---|---|---|
| A (`all1-w256`) | RTX 4090 | 40,000 | 2.6 steps/s (~4.3 h) |
| B (`all1-p128`) | RTX 4090 | 60,000 | ~6.2 steps/s (~2.7 h) |
| C's pretraining (`pt1`) | RTX 3090 | 21,890 | 4.4 h (the extraction of its data ~2.6 h) |
| C (`all1-w256-pt1`) | RTX 3090, then RTX 4090 | 30,000 | 5k in ~1 h, then 25k in ~2.8 h |
| D (`all1-r3d50`) | RTX 5090 | 40,000 | 1.54 steps/s (~7.2 h), activation checkpointing |
| D1 (`all1-r3d50-geom`) | B200 | 25,000 of 60,000 | 3.3–3.7 steps/s with the augmentation; 2.33 h |

## 1. The training data: all1

Every usable labelled object except the held-out items (`../SUPPLEMENTARY.md` §1), at ~9.6 µm (fine scans pooled 4×)
or the scan's own pitch (survey renders 8.64 / 9.362 µm, Diamond 7.91 µm):

| Group | Batch quota (of 64) | Supervised area | Source |
|---|---|---|---|
| PHerc0139 (official ink_9um corpus + survey renders) | 20 | 13.2 cm² | official labels, HF bucket `scrollprize/datasets/ink_9um`; official S3 renders |
| PHerc1667 (official corpus + Diamond renders) | 14 | 48.7 cm² | same |
| Paris 4 (official corpus + Diamond renders; w02 held out) | 7 | 157.2 cm² | same |
| PHerc0814 | 2 | 0.7 cm² | same |
| Fragments 1–5 | 6 | 23.0 cm² | infrared-traced fragment labels (EduceLab-Scrolls) |
| PHerc0841 ×3 | 5 | 6.8 cm² | official S3 ink labels |
| PHerc0009B | 6 | 5.1 cm² | official S3 ink labels |
| PHerc0500P2 | 4 | 4.5 cm² | official S3 ink labels |

It holds the official corpus (29 representations of PHerc0139, 1667, Paris 4, 0814), 10 official survey-scan renders of
labelled surfaces and 11 Diamond 7.91 µm renders (60 datasets in the training configuration). **Leakage guards:** every
held-out area loses a 2 mm band around it from training labels, and a same-papyrus guard removes supervision that traces a
held-out area again through another segment (for Paris 4 w02 it removed 11.2 mm² of w01 and its Diamond render). No
PHerc0211 data is in it. Every added item faces the official depth order (`ink9um orient`).

- **As trained:** the prepared data (~92 GB as split `.tar.zst` parts, built from the sources as below), then the all1
  layout on top of it:

  ```bash
  cd ink_detection/ink9um_train
  HF_TOKEN=<read token> bash scripts/setup.sh              # environment, official checkpoints, doctor, unit tests
  bash ../ink256_pretraining/scripts/setup.sh              # C's package in the same environment
  bash ../ink256_pretraining/scripts/finetune_data.sh      # the archive unpacked, then the all1 build
  source scripts/env_all1.sh
  ink9um prod config --run all1-w256 --patch 256           # -> runs/all1-w256/train_config.json
  ink9um prod verify --run all1-w256                       # the split check -> runs/all1-w256/data_check.json
  ```

  The all1 build has one step that needs a model, the registration re-check of the Paris 4 w07 Diamond render; it
  replays the result in A's run record (AUC 0.815 at the stored labels, best shift (−1, 0): trains) and then compares
  the built splits item by item with A's recorded splits.
- **From the public sources:** `source scripts/env_prod.sh; ink9um prod data` downloads and builds the official ink_9um
  labels, the official renders and S3 ink labels, the survey-scan and Diamond renders, the registration of each added
  representation and the same-papyrus guard (`src/ink9um_train/sources.py` lists every path and why); then `source
  scripts/env_all1.sh; ink9um prod all1-data --from-data $WORKSPACE/ink9um_prod/data --checkpoint <referee model>`
  makes the all1 layout. Fragments 1–5 and 6 come from the prepared archive only.

## 2. A and B (`all1-w256`, `all1-p128`)

The official recipe with the all1 data and quotas, a planned 104,167-step cosine (1,000 warm-up) stopped early, the
window of `--patch`, and the curated augmentation on the GPU (`src/ink9um_train/augment.py`: the official `default`
preset plus a free in-plane rotation (p 0.5) with a 0.85–1.0 scale (p 0.3), without the image inversion and the
blank-rectangle cutout). Batch 64, SGD 0.01 (momentum 0.99, Nesterov), weight decay 3e-5, gradient clip 1, fp16, seed 42;
a checkpoint and online validation (Paris 4 w02 fine) every 5,000 steps.

```bash
source scripts/env_all1.sh
ink9um prod train --run all1-w256 --patch 256 --compile --stop-at 25000
ink9um prod train --run all1-w256 --patch 256 --compile --resume $INK9UM_RUNS/all1-w256/ckpt_025000.pth --stop-at 40000
# A = all1-w256/ckpt_035000.pth (weights only: A_ckpt_035000.pth)
ink9um prod train --run all1-p128 --patch 128 --compile --stop-at 40000
ink9um prod train --run all1-p128 --patch 128 --compile --resume $INK9UM_RUNS/all1-p128/ckpt_040000.pth --stop-at 60000
# B = all1-p128/ckpt_035000.pth
```

`--resume` restores model, optimiser, schedule and step, and the batch sampler continues where it stopped;
`--compile` changes speed only.

## 3. C (`ink256_pretraining`, then `all1-w256-pt1`)

**Pretraining `pt1`** (no label; `../models/pretrained/C_pt1_masked_reconstruction/README.md`): A's network with a
reconstruction head, 60 % of the 16-px columns hidden, on flattened sheets fitted to the official m7 predictions of 41
volumes (17,234 cm²), the held-out items' surfaces excluded with a 2 mm margin; warm-up, constant rate, a 4,000-step
cool-down from step 17,890 to 21,890. **Then** A's recipe, data, quotas, schedule and augmentation from the export
(fresh ink head, weights only), 30,000 steps; C is the uniform average of checkpoints 20k, 25k, 30k.

```bash
cd ink_detection/ink256_pretraining
bash scripts/setup.sh                    # ink9um_train's environment + this package; selftest; unit tests
source scripts/env.sh
ink256pt volumes --check                 # every volume's CT and m7 reachable, on one grid
ink256pt exclusions                      # the held-out items' official meshes -> configs/exclusions.json
JOBS=6 bash scripts/run_extract.sh       # the 41 volumes, JOBS at a time, resumable
ink256pt pretrain --run pt1              # resumable; touch $PT_RUNS/pt1/COOLDOWN starts the cool-down
ink256pt export --ckpt $PT_RUNS/pt1/step_021890.pth --out $PT_RUNS/pt1/export.pth
bash scripts/finetune_data.sh            # A's all1 data, checked against A's splits
source ../ink9um_train/scripts/env_all1.sh
ink256pt finetune --run all1-w256-pt1 --init $PT_RUNS/pt1/export.pth --stop-at 30000
ink256pt evaluate                        # against A on the held-out items; the 20k-30k average
```

## 4. D (`all1-r3d50`)

The architecture of the official PHerc. 1667 ink models, a ResNet3D-50 encoder with a 2-D U-Net decoder (`src/ink9um_train/r3d.py`, entered into the official trainer and inference through a hook
when `INK9UM_ARCH=r3d50`; the trainer's He initialisation skipped), the encoder from `r3d50_KM_200ep.pth` (conv1's RGB
weights summed; not included, its source and sha256:
[`../models/pretrained/r3d50_KM_200ep/`](../models/pretrained/r3d50_KM_200ep/README.md)), a fresh decoder; A's data, quotas, augmentation, window, loss and schedule; AdamW 3e-4, weight decay
0.01; batch 64 in one pass with activation checkpointing.

```bash
source scripts/env_all1.sh; export INK9UM_ARCH=r3d50
ink9um prod config --run all1-r3d50 --patch 256 --arch r3d50 --r3d-checkpoint --r3d-init <r3d50_KM_200ep.pth>
ink9um prod verify --run all1-r3d50
ink9um prod train --run all1-r3d50 --patch 256 --compile --arch r3d50 --r3d-checkpoint --r3d-init <pth> --stop-at 10000
ink9um prod train ... --resume $INK9UM_RUNS/all1-r3d50/ckpt_010000.pth --stop-at 25000
ink9um prod train ... --resume $INK9UM_RUNS/all1-r3d50/ckpt_025000.pth --stop-at 40000
```

D is the greedy weight average of checkpoints 5k, 20k and 25k (`INK9UM_ARCH=r3d50 ink9um prod sentinel --name r3d
--runs all1-r3d50`, then `ink9um prod approach-d --name r3d`: averages, views, label thresholds).

## 5. D1 (`all1-r3d50-geom`)

D's recipe from the Kinetics encoder with `INK9UM_GEOM_AUG=default` (`src/ink9um_train/geom_aug.py`; design, physics,
unit checks and stress tests: `../SUPPLEMENTARY.md` §7 and `../code/ink_detection/ink9um_train/experiments/contact_flatten_aug/`), one
launch of a 60,000-step cosine (1,000 warm-up) with a checkpoint and online validation every 5k. The augmentation runs
one batch ahead on a side CUDA stream (`src/ink9um_train/overlap.py`: the same batches and draws).

| Augmentation (`geom_aug.DEFAULT`) | Windows (of the non-clean) | Core | Tail (a strong draw) |
|---|---|---|---|
| Contact: a real sheet from another window of the batch laid against the written face (or behind), fused to a few layers of air | 50 % | | always strong |
| Voxel size, 3-D (the scan's) | 40 % | 0.8–1.25× (9.6 µm read as 7.7–12 µm) | 0.65–1.55× |
| In-plane scale alone (writing, fibres) | 25 % | 0.87–1.15× | 0.7–1.42× |
| Thickness alone (depth) | 30 % | 0.8–1.25× | 0.62–1.6× |
| Depth-only blur | 20 % | σ 0.5–1.2 layers | 1.2–2.2 |
| Oblique sampling (the mesh normal off the sheet normal) | 30 % | 0–25° | 25–38° |
| Over-retrieved phase low-pass, H = 1 / (1 + b k²) | 30 % | b 0.5–3 | b 3–8 |
| In-plane warp / depth warp (flattening distortions) | 35 % / 35 % | | – |
| Ink contrast scaled or reversed, papyrus structure kept | p 0.3 | | – |

20 % of windows stay clean; at most two strong draws per window (contact kept). Labels and supervision stay bit-identical
or registered (unit checks 0.999–1.000).

The run (a GPU with ≥ 32 GB; `--r3d-checkpoint` on cards under ~48 GB):

```bash
source scripts/env_all1.sh; export INK9UM_ARCH=r3d50 INK9UM_GEOM_AUG=default
ink9um prod config --run all1-r3d50-geom --patch 256 --arch r3d50 --r3d-init <r3d50_KM_200ep.pth> --iterations 60000
ink9um prod verify --run all1-r3d50-geom
ink9um prod train --run all1-r3d50-geom --patch 256 --compile --arch r3d50 --r3d-init <r3d50_KM_200ep.pth> \
    --iterations 60000 --stop-at 60000
```

It was stopped after checkpoint 25k (the compute budget); it resumes exactly from
`../models/D1_ink9um_all1-r3d50-geom/checkpoints/ckpt_025000_full.pth` with `--resume`. D1 = the uniform average of 20k and 25k, read through 20 views
(`experiments/d1_eval/`: `d1_eval.py models | views | search | report`).

## 6. Scoring on the held-out items

| Model | Command / record |
|---|---|
| A, B | `ink9um prod sentinel --name all1 ...`; `ink9um prod readings --name all1 [--pipelines]` |
| C | `ink256pt evaluate` |
| D | `INK9UM_ARCH=r3d50 ink9um prod sentinel --name r3d --runs all1-r3d50`; `ink9um prod approach-d --name r3d` |
| D1 | `experiments/d1_eval/d1_eval.py` (`models`, `views`, `search`, `report`); its first evaluation `ink9um prod d1-lean` |
| E | `experiments/ensemble_labels/approach_e.py` on the re-rendered items (`python -m ink9um_train.depth_search items`, `thick`, `full`) |
| A–D, D1 through 20 views; combinations | `experiments/tta20/tta20.py` (maps of every view kept); `experiments/approach_g/` (`approach_g.py`, `union_veto.py`, `med_detect.py`) |

The items, the metrics and every number: `../SUPPLEMENTARY.md`.

## Seeds and repeatability

The supervised runs use the recipe's seed 42, C's pretraining seed 0. GPU training is not bit-for-bit repeatable
(non-deterministic kernels, fp16); the official seeds 42 / 43 of `scrollprize/ink_9um` differ by up to 0.065 AUC on the
official regions, the spread to expect between runs.
