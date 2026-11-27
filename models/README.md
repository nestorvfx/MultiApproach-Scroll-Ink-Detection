# The models

Five trained 9 µm ink-detection models, **A, B, C, D and D1**, and two readings made from them, **E** (their mean) and
**F** (where their confident marks agree). Every model reads a flattened sheet rendered from the CT along its mesh
(17 layers centred on the surface, one pixel per voxel) and returns an ink probability per pixel. None of them was
trained on PHerc0211.

| | A | B | C | D | D1 |
|---|---|---|---|---|---|
| Folder | [`A_ink9um_all1-w256`](A_ink9um_all1-w256/MODEL_CARD.md) | [`B_ink9um_all1-p128`](B_ink9um_all1-p128/MODEL_CARD.md) | [`C_ink9um_all1-w256-pt1`](C_ink9um_all1-w256-pt1/MODEL_CARD.md) | [`D_ink9um_all1-r3d50`](D_ink9um_all1-r3d50/MODEL_CARD.md) | [`D1_ink9um_all1-r3d50-geom`](D1_ink9um_all1-r3d50-geom/MODEL_CARD.md) |
| Network | official 9 µm recipe: 3-D stem + 2-D U-Net (`vesuvius_unet_3d_stem_2d`) | same | same | ResNet3D-50 encoder + 2-D U-Net decoder (the architecture of the official PHerc. 1667 ink models) | same as D |
| Window | 17 × 256 × 256 (2.46 mm at 9.6 µm) | 17 × 128 × 128 (1.23 mm) | 17 × 256 × 256 | 17 × 256 × 256 | 17 × 256 × 256 |
| Start | random | random | masked-reconstruction pretraining on 41 scan volumes ([`pretrained/`](pretrained/C_pt1_masked_reconstruction/README.md)) | Kinetics video encoder (not included: link and sha256 in [`pretrained/`](pretrained/r3d50_KM_200ep/README.md)) | Kinetics video encoder |
| Trained on | all1: ~259 cm² of labelled papyrus ([`../training/`](../training/README.md)) | all1 | all1 | all1 | all1 + geometric / contact / ink augmentation |
| Model file | `A_ckpt_035000.pth` (checkpoint 35k) | `ckpt_035000.pth` (checkpoint 35k) | `C_pt1_avg_20k-30k.pth` (average of 20k, 25k, 30k) | `D_greedy_5k-20k-25k.pth` (average of 5k, 20k, 25k) | `d1_avg_20k-25k.pth` (average of 20k, 25k) |
| Size | 191.7 MB | 138.4 MB | 191.6 MB | 333.6 MB | 333.6 MB |
| Reading (forward passes) | plain + 180° (2) | plain + 180° (2) | 180° + vertical flip (2) | plain + depth ×1.25 / in-plane ×0.8 + 180° (3) | the mean of 20 test-time views (20) |
| Ink found at FPR 0.5 %, 8 held-out items | 0.323 ± 0.030 | 0.284 ± 0.030 | 0.362 ± 0.031 | **0.380 ± 0.033** | 0.361 ± 0.030 |
| AUC / AP | 0.906 / 0.801 | 0.892 / 0.775 | 0.903 / 0.799 | 0.895 / 0.781 | 0.914 / 0.810 |
| Label thresholds: green / orange / red | ≥ 0.75 / ≥ 0.6 / ≤ 0.28 | ≥ 0.743 / ≥ 0.6 / ≤ 0.307 | ≥ 0.765 / ≥ 0.665 / ≤ 0.27 | ≥ 0.75 / ≥ 0.615 / ≤ 0.26 | ≥ 0.785 / ≥ 0.625 / ≤ 0.245 |
| Other checkpoints (`checkpoints/`) | 40k; 40k complete; the 20k + 30k + 35k average | – | 5k–30k; 30k complete; 33k cool-down | 5k–40k; 40k complete; 43k cool-down | 5k–25k; 25k complete |

The detection numbers share one protocol (the same 8 items, pixels, scorer and bootstrap draws; forward reading;
[`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md) §2). E and F:

| | E | F |
|---|---|---|
| What | the mean of A, B, C and D's probabilities (each the mean of its own views): 9 passes, no weights of its own ([`E_mean_of_A-D/`](E_mean_of_A-D/README.md)) | a panel, not a reading: per pixel, how many of A–E call it green and how many red, magenta where they conflict ([`F_agreement/`](F_agreement/README.md)) |
| Ink found at FPR 0.5 % | 0.366 ± 0.030 (AUC 0.920, AP 0.821) | – |
| Thresholds | ≥ 0.70 / ≥ 0.60 / ≤ 0.30 | each approach's own |

## Which one to use

From every reading measured on the held-out items ([`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md) §5; the cheapest within
noise of the best):

| Output | Use | Passes | Held-out result |
|---|---|---|---|
| **The ink map** (detection) | **D**'s reading | 3 | 0.379 held out by scroll, the best fixed reading; 40–100-pass ensembles are within noise of it |
| **Sure ink** (green, automatic labels) | **E**'s probability smoothed 0.05 mm ≥ 0.695 (E's own 0.70 is within the grid step) | 9 | 41.8 % of the ink at 0.39 % real errors (A: 30.7 %, 0.52 %); thresholds chosen held out: 46.2 % |
| **Sure no ink** (red) | the **median of A–D**: its maximum within ± 0.27 mm ≤ 0.31 | 9 (the same) | 40.3 % of the no ink, 0.19 % wrong (A: 23.2 %, 0.25 %) |
| **One model only** | **D1**: green where all 8 symmetry views are ≥ 0.75; red where none is > 0.29 | 8 | green 30.9 % (held out 31.6 %), red 26.6 % (27.7 %) |
| **A second opinion smaller than a letter** | **B** | 2 | a 1.23 mm window: no letter (2–3 mm) is the invention of one window |

The three recommended outputs come from one inference, the 9 passes E already runs (A, B, C, D at their production
views).

## Files in each model folder

| File | What |
|---|---|
| `MODEL_CARD.md` | what the model is, its data, training, selection, reading, rules, held-out results, limits |
| `approach.yaml` | the model as the pipeline reads it: file, network, views, directions, label rules, fine-tune optimiser |
| the model file (`.pth`) | the weights (in the Hugging Face model repository; `SHA256SUMS` beside it) |
| `checkpoints/` | the run's other checkpoints (in the Hugging Face model repository): weights-only files, read like the model, and one complete checkpoint (optimiser, schedule, step) to resume the run; its `README.md` says what each file is, `SHA256SUMS` their sha256 |
| `records/` | the training run's own records: configuration, run record (data, splits, quotas, augmentation), split check, sampling, online validation, held-out scores |
| `reports/` | the selection reports the model was chosen by |
| `LICENSE` | the weights' licence and the training data's terms |

**Loading.** Each model file is a weights-only checkpoint of the official trainer: {`config`, `step`, `model`} (a
weight average also names its members, `soup_of`). The official loader (and the pipeline's `ink9um_infer.py`) rebuilds
the network and its normalisation from the embedded configuration and reads `ema_model` when a checkpoint has one, else
`model`; the complete checkpoints in `checkpoints/` also hold the optimiser and schedule, so a run resumes from them
(`--resume`). C's pretraining (its export, checkpoints and last complete state) is in
[`pretrained/C_pt1_masked_reconstruction/`](pretrained/C_pt1_masked_reconstruction/README.md). D
and D1 need the r3d50 hook (`arch: r3d50`, `code/ink_detection_iteration/src/ink_iter/ink9um_r3d.py`). How to run any
of them on a sheet: [`../RUNBOOK.md`](../RUNBOOK.md).
