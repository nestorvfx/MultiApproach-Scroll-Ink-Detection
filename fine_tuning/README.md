# Fine-tuning and automatic labels: the iterative loop

The official route that read PHerc. 1667 (arXiv 2606.29085, Extended Data Fig. 7), as a pipeline (`ink-iter`,
`../code/ink_detection_iteration/`): read a scroll with models trained elsewhere, label the ink that becomes visible
on **training sheets**, fine-tune on those labels, read again, with **one sheet held out**: never labelled, never trained
on, read every iteration. Letters appearing there, in rows along the fibres, on papyrus nothing was trained on, are the
evidence.

1. **Render** (`ink-iter render`): every sheet rendered from the CT along its mesh, 33 layers, one pixel per voxel.
2. **Iteration 0** (`ink-iter start`, `ink-iter tta`): the stored models read every sheet; each is shown beside its
   automatic-label rules; optionally through 20 test-time views.
3. **Label** (a person): marks painted on a training sheet's grid.
4. **Fine-tune and read** (`ink-iter next`, `development/add_fine_tune.py`): chosen approaches fine-tuned from their
   stored weights on the marks plus automatic labels; every sheet read again.
5. **Judge** on the held-out sheet, against iteration 0 and the depth-reversed reading.

Worked example with every record: PHerc0211, iteration 0 → 1 ([`../pherc0211/README.md`](../pherc0211/README.md)).

## 1. Render

Per sheet, `data/renders/<sample>/<sheet>/surface.zarr`, 33 layers × H × W, uint8. A pixel's 3-D point is bilinear
between its four mesh cells; its normal comes from the cell grid smoothed by 2 cells, with one orientation for the whole sheet (the face most of
the sheet faces toward the scroll axis);
layer *k* samples the CT (trilinear) at point + (k − 16) · normal, one voxel apart. Layer 16 is the surface; the index
grows toward the scroll axis (the depth convention the models were trained with); the models read the 17 layers centred
on it (± 75 µm). The image shows the recto from the front, the official orientation (a mesh that shows it from behind is
refused, `recto_from_front` in `render.json`). Checked against the official renderer on an official mesh (PHerc0139 w025):
every layer correlates 0.91–0.93 with its official counterpart. Only the CT chunks the sheets pass through are fetched
from the open-data bucket. Views: `ct_surface.png` (mean of layers 15–17: the fibres), `ct_max.png` (maximum of layers
13–19: bright deposits).

## 2. Iteration 0: the approaches, each with its rules

Each approach reads with the official inference recipe (model and preprocessing from the checkpoint, per-window robust
normalisation, windows at 50 % overlap blended with a Hann weight, sigmoid), each view a transform of the render and its
inverse on the map, forward and depth-reversed. The grid `<short>__compare.jpg` shows per approach its map (its
within-sheet rank: black up to the sheet's median, white in its top 0.5 %) beside its **rules** on the CT surface:

| Tier | Rule (the approach's probability = the mean of its forward views) |
|---|---|
| **green**: almost certainly ink | smoothed by a Gaussian of 0.05 mm, ≥ the green threshold |
| **orange**: very likely ink (shown, never trained on) | the same, ≥ the orange threshold |
| **red**: almost certainly no ink | its maximum within ± 0.27 mm ≤ the red threshold, at least half of that window on the sheet's own surface |

Thresholds per approach: [`../models/README.md`](../models/README.md); how each was set and what it marks on labelled
data: [`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md) §3. **F**, the grid's last panel, adds up the green and red of every
approach shown (A–E; D1 too when a sample names it) per pixel. Also per sheet: the label-free cut (the depth-reversed reading as a decoy at nominal FDR 1 %), the agreement of the
approaches' top 1 %, and the numbers in `<short>__approaches.json`.

**The 20-view grid** (`ink-iter tta`, optional; `<short>__tta.jpg`): A, B, C, D each through the same 20 forward views
(the 8 symmetries of the square; in-plane ×0.8 / 0.9 / 1.15 / 1.3; depth ×1.25 with in-plane ×0.8; depth ×0.85 / ×1.15;
the 17-layer window moved −2 / −1 / +1 / +2 layers; blur 0.8 px), shown as:

| Panel | Reading | Green / red | Green found / real errors on the held-out items (its production reading) |
|---|---|---|---|
| AM | A, the mean of its 20 views | ≥ 0.715 / ≤ 0.28 | 37.2 % / 0.45 % (A: 29.7 % / 0.46 %) |
| AU, BU, CU, DU | the union of each approach's 20 views' rules | green where any view's green, red where any view's red and none green | 48.1 % / 3.1 %; 32.8 % / 1.4 %; 43.0 % / 2.6 %; 51.3 % / 2.2 % |
| All | the five panels together | magenta where one marks green and another red | – |

The unions are a wide net (1.5–1.9× the ink at 5–10× the real errors), not labels on their own; they feed the
automatic labels below through vote counts.

## 3. Labels

**Drawing** (training sheets only), on the map panels of `latest/training/<sheet>/<short>__compare.jpg` in any editor
that saves at the original size; `ink-iter grid-marks` maps the marks to full resolution (marks on a later iteration's
grid: `development/grid_diff_marks.py`; on a 20-view grid: `development/tta_grid_marks.py`):

| Paint | Means | Trains as |
|---|---|---|
| green `#00C800` | certain ink: a stroke you can see | ink; nothing within 1 mm of it becomes automatic no ink |
| orange `#FF8C00` | very likely ink | nothing (protected from automatic labels) |
| red `#FF0000` | papyrus certainly without ink | no ink |
| blue `#0064FF` | a whole letter, every stroke | ink; every unpainted pixel inside its bounding box is no ink |

**From marks to training labels** (`src/ink_iter/labels.py`): among the marks ink wins over no ink; the marks win over
automatic labels; the 3-pixel rim outside every ink mark is ignored (EduceLab's label-boundary filtering); unpainted pixels
within 1 mm of a green stroke are ignored (the rest of its letter may be ink). Every drawn pixel weighs 4 automatic
labels in the loss.

**Automatic labels** (`--auto`, `--tta-labels`):

| Source | Ink | No ink |
|---|---|---|
| an approach's rules (`--auto-models A,C`; default: no ink only) | its green (`--auto ink` or `--auto all`) | its red, in 1 mm discs, up to 3 × the sheet's ink (ink then 25 % of the supervision, its share in the models' training data) |
| the 20-view readings of iteration 0 (`--tta-labels`) | where ≥ 2 of the 80 views (A–D × 20) mark green | where ≥ k of the 5 panels (AM, AU, BU, CU, DU) mark red (`--tta-red-panels`, default 4), only where the whole ± 0.27 mm square is the sheet's own surface; up to 3 × each sheet's ink less its drawn no ink, the shortfall borrowed from sheets with pool to spare |

`--auto-sheets S` limits them to the sheets with drawings. `ink-iter labels <sample>` prints the areas by kind and
writes `<short>__labels_check.png` before any training.

**Better automatic labels, measured since** (not used by iteration 1; [`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md) §5):
green from E's mean ≥ 0.695 (41.8 % of the ink at 0.39 % real errors, against A's 30.7 % / 0.52 %); red from the median of
A–D ≤ 0.31 (40.3 % / 0.19 %); with D1 alone, its 8-view consensus.

## 4. The fine-tune

`ink-iter next <sample> --model D,B,A ...` (one run per approach, each on the same labels) or
`development/add_fine_tune.py <sample> <approach>` (one more approach into an existing iteration, on its exact labels;
it refuses unless they recompile pixel-identical). The official trainer and recipe (`villa/`, `aligned21_hybrid_3d2d`)
with these settings (`src/ink_iter/ink9um_finetune.py`, `ink9um_job.py`; defaults in `config/iteration.yaml`):

| Setting | Value |
|---|---|
| Start | the approach as stored (`--from 0`), weights only, fresh optimiser and schedule; the weight average (EMA, decay 0.99) starts from the loaded weights |
| Optimiser | 1/5 of each approach's own from-scratch peak: A, B, C the recipe's SGD (momentum 0.99, Nesterov) at 2e-3; D and D1 AdamW 6e-5 (weight decay 0.01); for batch 16 |
| Schedule | warm-up max(100 steps, 10 % of the run), then cosine to 0; gradient clip 1.0 |
| Batch | 16 windows of 17 × W × W (W = the model's window); `--batch 8` on a 6 GB GPU: the same windows in twice the steps, the rate (SGD × 0.5, AdamW × 0.707), EMA decay (0.99^0.5) and warm-up scaled |
| Loss | BCE with label smoothing 0.5 + Dice, on supervised pixels only; drawn pixels weigh 4 |
| Ink share | ≤ 25 % of the supervised pixels by default (the least certain automatic ink leaves first, drawn ink never); `--max-ink-share 0` = off |
| Augmentation | A–D: the official `spatial_only` (in-plane flips and 90° turns, depth order kept) and the 17-layer window shifted ± 2 layers |
| Windows | every window on a quarter-window grid holding at least one supervised pixel, shuffled without replacement, every labelled sheet in one set |
| Seed | 42 (`INK_FINETUNE_SEED` sets another) |

**D1's fine-tune** keeps the augmentation D1 was trained with: `--augmentation curated --geom-aug default` (the stored
models' GPU graph, then D1's geometric, contact and ink augmentation; `src/ink_iter/ink9um_geom_aug.py`, vendored from
ink9um_train), with D's optimiser. On a sample whose `pipeline.yaml` names D1 (its weights in
`$INK_MODELS/ink9um_all1-r3d50-geom/`), `ink-iter next <sample> --model D1` and `ink-iter experiment ... --model D1`
fine-tune it so; its entry carries the augmentation and optimiser (PHerc0211's iteration 1:
`development/add_fine_tune.py PHerc0211 D1 --steps 250 --batch 8`, on the labels D, B and A trained on). A fine-tune
moves a model's probability scale (up for A, B and D; for D1's 20-view mean toward the middle, so that on PHerc0211 its
own green marked 2.43 mm² of the held-out sheet against 6.07 as stored): the rules' thresholds were set on the stored
models and should be re-chosen for a fine-tuned model before its automatic labels are trusted.

**Weights-only export**: `development/export_weights.py` writes each run's weight average as `run/ckpt_<step>_weights.pth`
({config, step, model}), which the inference reads as it reads the training checkpoint.

## 5. Judging an iteration

- **The held-out sheet is the test**: `latest/validation/<sheet>/<short>__progress.jpg` shows every iteration's model
  side by side on one scale.
- **Drift**: the held-out sheet's share above 0.5. A fine-tune that raises it on every sheet has learned "ink is common
  here", not strokes.
- **The decoy**: a real stroke is absent from the depth-reversed reading; labels drawn on other sheets can raise both
  readings together, so green area alone is not evidence.
- **The statistics describe the maps, not accuracy**: the held-out sheet is judged by its image and its decoy.

## 6. Commands

```bash
ink-iter start <sample> --holdout <sheet>        # render + split + iteration 0 (every approach as stored)
ink-iter tta <sample> --iteration 0              # the 20-view readings (the source of --tta-labels)
# paint on latest/training/<sheet>/<short>__compare.jpg, then:
ink-iter grid-marks <sample>                     # the marks -> <short>__draw.png at full resolution
ink-iter labels <sample> --tta-labels            # what training would use, by kind
ink-iter next <sample> --model D --from 0 --tta-labels --auto-sheets <sheet> --steps 250 --batch 8 --forward-only
python development/add_fine_tune.py <sample> B --steps 1000 --forward-only     # another approach, the same labels
ink-iter status <sample>                         # iteration, split, labelled areas
```

Every command and option: `ink-iter <command> --help` and `../code/ink_detection_iteration/src/ink_iter/cli.py`.
