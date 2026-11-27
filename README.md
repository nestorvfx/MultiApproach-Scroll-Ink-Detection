# Multi-approach ink detection for 9 µm scans of the Herculaneum scrolls

[![Trained models on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg)](https://huggingface.co/nestorvfx/Five-Ink-Detection-Models-plus-Extras)
[![C's pretraining data on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/dataset-on-hf-md.svg)](https://huggingface.co/datasets/nestorvfx/vesuvius-ink256-pretrain-sheets)

Five ink-detection models for the ~9 µm X-ray CT scans of the Herculaneum scrolls (the open-data survey scans at 8.64
and 9.362 µm), trained separately on the same labelled data, each made into an **approach**: the trained network
together with what was measured and chosen for it on held-out labelled data, namely the checkpoint or weight average,
the test-time views it is read through and its automatic-label rules. The approaches are **A, B, C, D and D1**; **E** is
the mean of A–D and **F** shows where they agree.

What the repository provides:

- **The approaches, ready to run** on any tifxyz mesh (the official format): a pipeline that renders the sheet from the
  open CT, reads it, marks each approach's automatic labels and fine-tunes; the trained models and every checkpoint
  are on Hugging Face.
- **The training code and recipes** of all five, with their configurations and run records.
- **Automatic labels, measured**: which reading marks sure ink and which sure no ink, at what purity; thresholds chosen
  by a fixed rule and checked by leaving each scroll out.
- **Fine-tuning on a few drawn labels**: the iterative loop, its settings and full records, shown on an unread scroll,
  PHerc0211.
- **Test-time views, combinations and other measurements**: which views and ensembles pay for detection and for
  labels, and how the render and the mesh shape a reading.
- **C's pretraining data**: flattened sheets of 41 open-data scan volumes, on Hugging Face.

## The approaches

The labelled data, the same for all five, is **all1**: the official ink_9um corpus (PHerc0139, PHerc1667, PHerc. Paris
4, PHerc0814), PHerc0841 ×3, PHerc0009B, PHerc0500P2 and Fragments 1–5, with 10 survey-scan (8.64 / 9.362 µm) and 11
Diamond (7.91 µm) renders of labelled surfaces: ~259 cm² of labelled papyrus at its own pitch (7.91–9.6 µm). It holds
nothing of PHerc0211 or PHerc1447, and the eight held-out items are cut out of it with a 2 mm gap and a same-papyrus
guard (C's pretraining also leaves out their surfaces, with a 2 mm margin).

| | Network | Starts from | Pretrained on | Trained on | The model |
|---|---|---|---|---|---|
| **A** | the official 9 µm network `vesuvius_unet_3d_stem_2d` (a 3-D stem over the 17 CT layers feeding a 2-D U-Net), 256-px window (2.46 mm) | random weights | – | all1, 40k steps of a planned 104k-step cosine | checkpoint 35k |
| **B** | the same, at the official recipe's 128-px window (1.23 mm) | random weights | – | all1, 60k steps | checkpoint 35k |
| **C** | A's network | its label-free pretraining | masked reconstruction on flattened sheets of 41 open-data scan volumes (17,234 cm², no labels; [`vesuvius-ink256-pretrain-sheets`](https://huggingface.co/datasets/nestorvfx/vesuvius-ink256-pretrain-sheets)), 21,890 steps | all1, 30k steps | uniform average of checkpoints 20k, 25k, 30k |
| **D** | a ResNet3D-50 encoder, each stage max-pooled over depth, with a 2-D U-Net decoder: the architecture of the official PHerc. 1667 ink models, not their weights | video weights for the encoder ([3D-ResNets-PyTorch](https://github.com/kenshohara/3D-ResNets-PyTorch)), a fresh decoder | Kinetics-700 + Moments in Time (video, no CT) | all1, 40k steps | greedy weight average of checkpoints 5k, 20k, 25k |
| **D1** | D's network | the same video weights | the same | all1 with physical augmentation that keeps the labels true; 25k of a planned 60k steps | uniform average of checkpoints 20k and 25k |

**The recipe.** All five are trained by the official ScrollPrize/villa trainer with the official 9 µm ink recipe
(`aligned21_hybrid_3d2d`, the recipe of `scrollprize/ink_9um`): 17-layer windows centred on the surface (C, D and D1 at
A's 256 px), robust median / MAD normalisation, BCE with label smoothing plus Dice, batches of 64 drawn with fixed
quotas per data source. A, B and C keep the recipe's SGD; D and D1 use AdamW, as in the PHerc. 1667 recipe. The augmentation is the
recipe's own, run on the GPU, with a free in-plane rotation and a 0.85–1.0 scale added and its image inversion and
blank-rectangle cutout left out. D1 adds augmentation for what the training corpus lacks and unread scrolls
have: the next winding laid against the written face, other voxel sizes, writing sizes and sheet thicknesses,
flattening warps, oblique sampling, softer scans (an over-retrieved phase low-pass, depth blur) and ink contrast scaled
or reversed; 20 % of windows stay clean ([`training/`](training/README.md) §5, [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §7).

C's pretraining gains +0.040 ± 0.019 over A by a rule fixed before scoring. **E** is the mean of A–D's probabilities
and has no weights of its own. **F** is the pipeline's agreement panel: per pixel, how many of A–E call it sure ink or
sure no ink. Model cards, files, checksums and checkpoints: [`models/`](models/README.md); commands, configurations,
GPUs and times: [`training/`](training/README.md); each model's run records: `models/<model>/records/`.

## Held-out results

Measured on eight public labelled items none of the five trained on (~9 cm², five scrolls; one protocol,
[`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §1–3) and, after every choice was made, on two labelled windings of PHerc1447 at
8.64 µm (§2). *Ink found at FPR 0.5 %*: per item, the share of the labelled ink above the threshold that marks 0.5 % of
the labelled no ink as ink; the mean over the items ± a paired bootstrap SE.

| | A | B | C | D | D1 | E (mean of A–D) |
|---|---|---|---|---|---|---|
| Ink found at FPR 0.5 %: 8 items (six ESRF items ¹) | 0.323 ± 0.030 (0.257) | 0.284 ± 0.030 (0.235) | 0.362 ± 0.031 (0.314) | **0.380 ± 0.033** (**0.317**) | 0.361 ± 0.030 (0.287) | 0.366 ± 0.030 (0.306) |
| AUC / AP | 0.906 / 0.801 | 0.892 / 0.775 | 0.903 / 0.799 | 0.895 / 0.781 | 0.914 / 0.810 | **0.920 / 0.821** |
| PHerc1447 (8.64 µm): ink found / AUC | 0.193 / 0.779 | 0.169 / 0.792 | 0.189 / 0.811 | 0.240 / 0.793 | 0.211 / 0.818 | **0.243 / 0.833** |
| Sure ink (green): found / real errors ² | 30.7 % / 0.52 % | 17.0 % / 0.27 % | 28.1 % / 0.41 % | 32.5 % / 0.32 % | 17.8 % / 0.15 % | 41.8 % / 0.39 % |
| Sure no ink (red): found / wrong ² | 23.2 % / 0.25 % | 16.2 % / 0.16 % | 16.1 % / 0.02 % | 3.0 % / 0.00 % | 12.7 % / 0.07 % | 38.7 % / 0.25 % |
| Passes per sheet / weights | 2 / 191.7 MB | 2 / 138.4 MB | 2 / 191.6 MB | 3 / 333.6 MB | 20 / 333.6 MB | 9 / – |

Bold: the best of each detection row. ¹ The eight items less Paris 4 w02's two renders: the only held-out items no
official 9 µm model trained on. ² The automatic labels, each approach at its own thresholds (E: 0.695 / 0.315; the
pipeline rounds them to 0.70 / 0.30; the rules: [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §3). Found: the share of the
labelled class marked; wrong: the share of the marks on the other class; real errors: wrong ink marks farther than
0.1 mm from a labelled stroke. Pixels pooled over the 8 items.

![Fragment 6, held out from every model: ink found, missed and false for A, B, C, D, D1 and E at a 0.5 % false-positive rate](supplementary/figures/items_frag6_scored.png)

**Which to use** (the cheapest reading within noise of the best; [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §5):

| For | Use | Held-out result |
|---|---|---|
| the ink map | **D** (3 passes) | 0.379 held out by scroll; ensembles of 40–100 passes are within noise of it |
| sure ink (green) | **E**'s mean ≥ 0.695 (9 passes) | 41.8 % of the ink at 0.39 % real errors (A: 30.7 %, 0.52 %) |
| sure no ink (red) | the **median of A–D** ≤ 0.31 (the same 9 passes) | 40.3 % of the no ink at 0.19 % wrong (A: 23.2 %, 0.25 %) |
| one model only | **D1** (8–20 passes) | the best AUC / AP of the single models; 8-view consensus labels 30.9 % green, 26.6 % red |

The first three come from one inference, the 9 passes E already runs. Every figure: [`supplementary/`](supplementary/README.md).

## Quick start

```bash
cd code/ink_detection_iteration
bash scripts/setup.sh && source scripts/env.sh   # Linux + NVIDIA GPU: two pinned environments, the five models
ink-iter doctor                                  # A, B, C, D each predict a synthetic surface
# a tifxyz sheet and its sheets.json in iterations/Custom/MySample/ (example: pherc0211/samples/PHerc0211/sheets.json)
python scripts/custom_sample.py iterations/Custom/MySample/sheets.json
ink-iter start MySample --holdout <sheet>        # render from the open CT; A, B, C, D, E read it; the grid with F
ink-iter tta MySample --iteration 0              # optional: A-D through 20 test-time views
```

D1 is optional: name it in the sample's `pipeline.yaml` (`approaches: [A, B, C, D, E, D1]`) to read it with the others,
or run it as one inference job ([`RUNBOOK.md`](RUNBOOK.md) §4); its entry, the same as in `config/iteration.yaml`, is
[`models/D1_ink9um_all1-r3d50-geom/approach.yaml`](models/D1_ink9um_all1-r3d50-geom/approach.yaml). Every step, from
rendering to replaying a recorded fine-tune: [`RUNBOOK.md`](RUNBOOK.md).

## Fine-tuning and automatic labels

The iterative route that read PHerc. 1667, as a pipeline: read a scroll with the stored approaches; on training sheets,
draw the ink that becomes visible (four colours: certain ink, very likely, no ink, a whole letter); add automatic
labels; fine-tune from the stored weights; read again. One sheet is held out, never labelled and never trained on:
letters appearing there, and not in its depth-reversed reading, are the evidence. The loop, its settings and how to run
it on new sheets: [`fine_tuning/README.md`](fine_tuning/README.md); its first round on an unread scroll:
[the worked example](#worked-example-pherc0211-iterations-0-and-1).

Each approach's automatic labels are green (almost certainly ink), orange (very likely ink; shown, never trained on)
and red (almost certainly no ink), at thresholds listed in [`models/`](models/README.md) and set as in
[`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §3. These thresholds were set for the stored models; fine-tuning can shift a
model's probability scale, so for a fine-tuned model they likely need setting again, though used as they are they still
give rougher automatic labels.

<!-- COMPARISON: start. This section, the section "Comparison" of SUPPLEMENTARY.md and the folder
supplementary/comparison/ hold everything measured on other models; removing the three leaves the release complete. -->

---

## Comparison: the official 9 µm model, Reader V3 and the First Letters sheets

This section, and only this section, measures models other than this repository's: two public 9 µm ink models, the
official [`scrollprize/ink_9um`](https://huggingface.co/scrollprize/ink_9um) (seed 43, the uniform weight average of
its steps 10k, 20k, 30k, read through the 4-pass) and [Reader V3](https://github.com/DomRusso2/reader-v3) (one pass),
every model read by the same engine (the official inference recipe). Four tests, in this order:

1. PHerc1447, an 8.64 µm scroll none of them trained on;
2. the six ESRF items, the only held-out items no official 9 µm model trained on;
3. the First Letters sheets;
4. PHerc0211 QX58, the held-out sheet of the worked example below.

Ink found at FPR 0.5 % as above, measured for this comparison; records, figures and how they were made:
[`supplementary/comparison/`](supplementary/comparison/README.md); every detail: [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md),
"Comparison".

![Ink found at a 0.5 % false-positive rate: A–E and D1 beside the official model and Reader V3, on the six ESRF items and PHerc1447](supplementary/comparison/figures/cmp_detection.png)

### 1. PHerc1447: an 8.64 µm scroll none of them trained on

Two windings with public human ink labels ([PHerc. 1447 surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces),
scored inside their certainty mask); none of the models below trained on any of PHerc1447 (C's label-free pretraining
saw its CT).

| | A | B | C | D | D1 | E | official `ink_9um` | Reader V3 |
|---|---|---|---|---|---|---|---|---|
| Ink found at FPR 0.5 % (mean of w058, w060) | 0.193 | 0.169 | 0.189 | 0.240 | 0.211 | **0.243 ± 0.020** | 0.122 ± 0.015 | 0.192 ± 0.020 |
| w058 / w060 | 0.249 / 0.137 | 0.214 / 0.125 | 0.247 / 0.130 | **0.314** / 0.166 | 0.259 / 0.163 | 0.301 / **0.185** | 0.201 / 0.043 | 0.225 / 0.160 |
| AUC / AP | 0.779 / 0.643 | 0.792 / 0.635 | 0.811 / 0.673 | 0.793 / 0.673 | 0.818 / 0.692 | **0.833 / 0.711** | 0.709 / 0.532 | 0.810 / 0.671 |

Paired, on the same pixels: E − Reader V3 +0.050 ± 0.016, D − Reader V3 +0.048 ± 0.019; E − official +0.121 ± 0.017.
A, C and D1 are within noise of Reader V3, B just below it.

![PHerc1447 w058: every model's ink map](supplementary/comparison/figures/pherc1447_w058_raw.png)

At the metric's threshold (ink found, missed, false): [w058](supplementary/comparison/figures/pherc1447_w058_scored.png);
w060: [ink maps](supplementary/comparison/figures/pherc1447_w060_raw.png),
[at the threshold](supplementary/comparison/figures/pherc1447_w060_scored.png).

### 2. The six ESRF items

The only held-out items no official 9 µm model trained on (Reader V3 trained on other segments of PHerc0139 and
PHerc0814, not these; Paris 4 w02 is left out here: both trained on it):

| | A | B | C | D | D1 | E | official `ink_9um` | Reader V3 |
|---|---|---|---|---|---|---|---|---|
| Ink found at FPR 0.5 % | 0.257 | 0.235 | 0.314 | **0.317** | 0.287 | 0.306 | 0.233 (recorded 0.231; seed 42: 0.210) | 0.187 |
| AUC / AP | 0.892 / 0.770 | 0.880 / 0.750 | 0.887 / 0.767 | 0.871 / 0.735 | 0.896 / 0.771 | **0.906 / 0.791** | 0.844 / 0.693 | 0.886 / 0.725 |

On Fragment 6 the official final checkpoints (75k) reach AUC / AP 0.746 / 0.357 and 0.768 / 0.442 (seeds 42 / 43);
A, C, D 0.920 / 0.735, 0.933 / 0.726, 0.896 / 0.669 (the official figures from another evaluation protocol:
[`SUPPLEMENTARY.md`](SUPPLEMENTARY.md), "Comparison"). The official model was trained on the official corpus (119 cm²
of four scrolls), this repository's models on all1, ~259 cm²: the same corpus plus five more labelled segments,
Fragments 1–5, survey-scan and Diamond renders. **Automatic labels:** the official seeds mark under 0.1 % of the ink at
98 % precision on these items.

![Fragment 6: D and E beside the official model and Reader V3, ink found, missed and false](supplementary/comparison/figures/cmp_frag6_scored.png)

### 3. The First Letters sheets

The meshes and images supplied with five First Letters prize-winning submissions, used here for comparison only; all
credit for them goes to their authors, linked below. Each mesh is rendered from the open CT by the pipeline, read by
the models above and shown beside the submitted image. None of the models trained on these sheets (C's label-free
pretraining included their scrolls' CT, without labels). Sources:
[PHerc. 343](https://github.com/Nieuwlaar/pherc343-first-letters),
[PHerc. 306B](https://github.com/SirProdigle/pherc0306b-first-letters),
[PHerc. 211](https://drive.google.com/drive/folders/1bvKolL_TIE3k5Ixi1qlOiAmofQ6r2ocH),
[PHerc. 846A](https://github.com/jeff-j-chen/HercUeNet),
[PHerc. 846B](https://github.com/brkzak/Pherc0846B_submission).

![The First Letters sheets: each submitted image beside D1, E, the official model and Reader V3](supplementary/comparison/figures/fl_overview.png)

Each sheet with every model: [343](supplementary/comparison/figures/fl_PHerc0343.png),
[306B](supplementary/comparison/figures/fl_PHerc0306B.png), [211](supplementary/comparison/figures/fl_PHerc0211_line2.png),
[846A](supplementary/comparison/figures/fl_PHerc0846A.png), [846B](supplementary/comparison/figures/fl_PHerc0846B.png).
The renders, their orientation and a check of their depth order: [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md), "Comparison".

### 4. PHerc0211 QX58

The held-out sheet of the worked example (next section): D1 and E as stored beside the official model
and Reader V3, each beside its depth-reversed reading (the same layers in reverse order: the control).

![PHerc0211 QX58: D1 and E beside the official model and Reader V3, each beside its depth-reversed control](supplementary/comparison/figures/cmp_qx58.png)

---

<!-- COMPARISON: end -->

## Worked example: PHerc0211, iterations 0 and 1

PHerc0211 (scan 20250821151803, 9.362 µm) is an unread scroll and one of the First Letters prize scrolls. Two sheets:
the held-out QX58 (602.5 mm²) and the training sheet site1s2 (415.6 mm²; 4 whole letters and 12.4 mm² of strokes drawn
on it). Iteration 0 reads every approach as stored; iteration 1 fine-tunes D, B, A and D1 on site1s2 alone and reads
QX58 again. Every number and record: [`pherc0211/README.md`](pherc0211/README.md).

| Certain ink on the held-out sheet (mm²) | A | B | C | D | E | D1 |
|---|---|---|---|---|---|---|
| iteration 0: as stored, nothing of PHerc0211 trained | 13.66 | 8.60 | 11.91 | 14.00 | 15.55 | 6.07 |
| iteration 1: D, B, A, D1 fine-tuned on site1s2 alone (49.7 mm² ink, 73.7 mm² no ink) | 39.17 | 25.54 | 11.91 (not fine-tuned) | 35.64 | 29.48 | 2.43 ¹ |

¹ D1's own thresholds, set on its stored model, do not carry over to its fine-tune: its share above 0.5 rises from
11.6 % to 19.3 % like the others', but its 20-view mean moves toward the middle.

The area is a count, not a score: a fine-tune also raises the held-out sheet's share above 0.5 (A: 10.5 % to 20.7 %),
so a larger area is not by itself more ink found. The judgement is the image against iteration 0 and against the depth-reversed reading:

![PHerc0211 QX58, held out: E, D1, D, A and B at iterations 0 and 1, each beside its depth-reversed control](supplementary/figures/pherc0211_iterations.png)

## Repository

| Path | What |
|---|---|
| [`models/`](models/README.md) | A, B, C, D, D1 (model cards, `approach.yaml`, records, selection reports, checkpoint lists), E, F; `pretrained/`: C's pretraining, and where to get D's and D1's video encoder |
| [`training/`](training/README.md) | how the five were trained: the all1 data, the recipes, the commands |
| [`fine_tuning/`](fine_tuning/README.md) | the iterative loop: labels, automatic labels, the fine-tune |
| [`pherc0211/`](pherc0211/README.md) | the worked example: both sheets (tifxyz), iterations 0 and 1, labels, fine-tune runs, every number |
| [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md), [`supplementary/`](supplementary/README.md) | every metric and where it is recorded; the figures |
| [`RUNBOOK.md`](RUNBOOK.md) | every step as commands |
| [`code/`](code/README.md) | `ink_detection_iteration` (the pipeline, CLI `ink-iter`, with the vendored official `villa` package), `ink_detection/ink9um_train` (A, B, D, D1, the scoring), `ink_detection/ink256_pretraining` (C) |

The weights are in the Hugging Face model repository **[Five Ink Detection Models (+ Extras)](https://huggingface.co/nestorvfx/Five-Ink-Detection-Models-plus-Extras)**
(`nestorvfx/Five-Ink-Detection-Models-plus-Extras`): the five models, every other checkpoint of their runs, the weight
averages, C's pretrained network and the PHerc0211 fine-tunes, with the model cards and every file's sha256 in
`CHECKSUMS.sha256`. C's pretraining data: [`nestorvfx/vesuvius-ink256-pretrain-sheets`](https://huggingface.co/datasets/nestorvfx/vesuvius-ink256-pretrain-sheets).

## Limits

- **A small test set:** eight held-out items (~9 cm², five scrolls), and every choice was made on them. Differences
  under ~0.02–0.03 in detection and ~4–5 points in labels are ties; the absolute numbers are optimistic (by how much
  is measured by leaving each scroll out).
- **Few survey-scan items:** only two small held-out items are 9.362 µm survey-scan renders, the format of the unread
  scrolls; at 8.64 µm there are PHerc1447's two windings, measured after every choice was made.
- **Fine-tuned models** are not scored on public ground truth, and their label thresholds were set on the stored models.
- **C's label-free pretraining** included PHerc0211's and PHerc1447's CT.

More (text-dense items, hand-traced labels, one seed per model): [`SUPPLEMENTARY.md`](SUPPLEMENTARY.md) §10.

## Licence, data, citation

Code MIT; model weights, records, meshes, labels and maps CC BY-NC 4.0; documents CC BY 4.0 ([`LICENSE`](LICENSE)). The
models were trained on Vesuvius Challenge data (CC BY-NC 4.0; the data agreement) and the EduceLab-Scrolls dataset:
attributions, citations and terms in [`NOTICE.md`](NOTICE.md).
