# PHerc0211: the models on an unread scroll, iteration 0 and iteration 1

PHerc0211, scan volume 20250821151803 (9.362 µm, open data), one of the First Letters prize scrolls: an unread scroll
read by these models. Two sheets:

| Sheet | Role | Area | Mesh |
|---|---|---|---|
| **site3s1_QX58** | **held out**: never labelled, never trained on, read every iteration | 602.51 mm² (270,467 cells of 47.46 µm) | [`sheets/validation_site3s1_QX58/`](sheets/validation_site3s1_QX58/README.md) |
| **site1s2_sel_v3final** | **training**: the sheet a person labelled | 415.56 mm² (185,904 cells) | [`sheets/training_site1s2_sel_v3final/`](sheets/training_site1s2_sel_v3final/) |

QX58 is the newest version of PHerc0211's site 3 sheet 1: an earlier, officially flattened version of this sheet
(475.75 mm²) kept fixed as the core, expanded by 91,621 cells approved block by block by a person, then flattened with
the core fixed (469.46 mm² of QX58 lie inside the core's outline). site1s2 is PHerc0211 site 1 sheet 2, corrected tile
by tile and officially flattened. No ink model, prediction or label was used to make either sheet. The two sheets
share no papyrus: QX58's core lies 17.72 mm from site1s2 at the nearest (median 29.7 mm); the cells QX58 adds outside
it lie along its rim.

Both iterations ran as one sample (`samples/PHerc0211/`: QX58 held out, site1s2 training; approaches A, B, C, D, E,
D1), rendered from the open CT with one normal orientation per sheet (97.8 % of QX58's cells and 99.6 % of site1s2's
face the scroll axis; `renders/*/render.json`). Iteration 0 reads every approach as stored; iteration 1 fine-tunes
D, B, A and D1 on the same labels of site1s2 alone and reads the held-out sheet again.

Image: [`../supplementary/figures/pherc0211_iterations.png`](../supplementary/figures/pherc0211_iterations.png) (QX58
whole: E, D1, D, A, B at iterations 0 and 1, each beside its depth-reversed reading; made from the rerun's maps).

## Iteration 0: every approach as stored (nothing of PHerc0211 trained)

On the held-out sheet QX58 (`iteration_0/validation_QX58/site3s1_QX58__approaches.json`; certain ink = green, very
likely = orange, no ink = red, each at its approach's own thresholds):

| | A | B | C | D | E | D1 (20 views) |
|---|---|---|---|---|---|---|
| share of the sheet above 0.5 | 10.5 % | 13.1 % | 13.3 % | 12.2 % | 10.1 % | 11.6 % |
| certain ink (mm²) | 13.66 | 8.60 | 11.91 | 14.00 | 15.55 | 6.07 |
| very likely (mm²) | 38.25 | 39.69 | 34.23 | 48.00 | 33.51 | 39.79 |
| no ink (share of the sheet) | 9.5 % | 5.0 % | 5.7 % | 0.4 % | 13.5 % | 11.4 % |
| label-free cut (share above it) | 0.0100 | 0.0037 | 0.0026 | 0.0002 | 0.0272 | 0.0100 |

- **The label-free cut**: the share of the sheet above the threshold at which the depth-reversed reading (the decoy)
  estimates 1 % false ink; higher means more of the forward reading stands above its own control.
- **F**: green by exactly 1 / 2 / 3 / 4 / 5 / 6 of A–E and D1: 8.85 / 4.24 / 3.53 / 2.89 / 2.76 / 2.75 mm² (any 25.02);
  red by any 157.21 mm²; green by some and red by others 0.13 mm².
- **Agreement** of the top 1 % (chance 0.01): A ∩ E 0.753, B ∩ E 0.697, C ∩ E 0.636, D ∩ E 0.539, D1 ∩ E 0.563;
  A ∩ B 0.556, A ∩ D 0.443, D ∩ D1 0.552.
- **The 20-view readings** of A–D (`iteration_0/*/tta/`, `__tta.json`): the AM / AU / BU / CU / DU panels, the source
  of iteration 1's automatic labels.

On the training sheet site1s2 at iteration 0 (`iteration_0/training_site1s2/`): A 0.129 above 0.5 / 8.96 mm² certain /
30.82 very likely; B 0.126 / 3.70 / 25.33; C 0.178 / 8.17 / 29.60; D 0.153 / 8.20 / 35.89; E 0.121 / 10.84 / 25.10;
D1 0.132 / 3.98 / 30.56 (red 46.11 mm²).

## Iteration 1: D, B, A and D1 fine-tuned on site1s2 alone

**Labels** (`iteration_1/labels/site1s2_sel_v3final/`: the marks as drawn, what trained, the areas):

| | Ink (mm²) | No ink (mm²) |
|---|---|---|
| Drawn: strokes (green), 4 whole letters (blue), red, letter boxes | strokes 12.39, whole letters 16.81 | red 11.83, letter boxes 13.20 |
| Automatic, from iteration 0's 20-view readings (ink ≥ 2 of 80 views green; no ink ≥ 2 of 5 panels red) | 20.47 | 48.67 |
| **Total** | **49.66** | **73.70** (1.48 × the ink) |

39.06 mm² around the partial strokes were ignored. The marks were drawn by a person on site1s2's iteration-0 grid (the
same pixel grid as this render) and are used unchanged (`__labels_drawn.png`); no label of QX58 or of any other sheet
was used.

**The fine-tunes** (`iteration_1/fine_tune_runs/<run>/`: `job.json`, `train_config.json`, `train.log`, the exact
training arrays `labels/<sheet>/ink.png` + `supervision.png`; weights `run/ckpt_<step>_weights.pth` in the Hugging
Face model repository, sha256 in `CHECKPOINTS.sha256`). Each from its stored model, on the same labels; each then read both sheets
in both depth orders:

| Approach | Run | Steps × batch | Optimiser | Augmentation | Loss first → last |
|---|---|---|---|---|---|
| D@it1 | `iter_01_D_w4_tta00v2r2_ink9um` | 500 × 8 | AdamW 4.24e-5, warm-up 200 | `spatial_only` | 0.517 → 0.498 |
| B@it1 | `iter_01_DB_w4_tta00v2r2_B_ink9um` | 1,000 × 16 | SGD 2e-3, warm-up 100 | `spatial_only` | 0.575 → 0.505 |
| A@it1 | `iter_01_DBA_w4_tta00v2r2_A_ink9um` | 500 × 8 | SGD 1e-3, warm-up 200 | `spatial_only` | 0.502 → 0.484 |
| D1@it1 | `iter_01_DBAD1_w4_tta00v2r2_D1_ink9um` | 500 × 8 | AdamW 4.24e-5, warm-up 200 | `curated` + D1's geometric / contact / ink augmentation | 0.542 → 0.533 |

Weight average 0.995 at batch 8 (0.99 at 16), drawn pixels weigh 4, ink-share cap off, seed 42; 500 × 8 is the recipe's
250 × 16 at batch 8 (the learning rate scaled by the square root for AdamW, linearly for SGD). C was not fine-tuned in
iteration 1 (it shows as stored); E = the mean of A@it1, B@it1, C, D@it1.

**On the held-out sheet QX58** (`iteration_1/validation_QX58/site3s1_QX58__approaches.json`):

| | A@it1 | B@it1 | C (as stored) | D@it1 | E | D1@it1 |
|---|---|---|---|---|---|---|
| share above 0.5 (iteration 0) | 20.7 % (10.5 %) | 20.1 % (13.1 %) | 13.3 % | 19.7 % (12.2 %) | 15.9 % (10.1 %) | 19.3 % (11.6 %) |
| certain ink, mm² (iteration 0) | 39.17 (13.66) | 25.54 (8.60) | 11.91 | 35.64 (14.00) | 29.48 (15.55) | 2.43 (6.07) |
| very likely, mm² | 85.49 | 76.77 | 34.23 | 79.30 | 56.12 | 71.34 |
| no ink (share) | 11.4 % | 12.0 % | 5.7 % | 18.5 % | 14.3 % | 0.0 % |
| label-free cut | 0.0000 | 0.0033 | 0.0026 | 0.0004 | 0.0128 | 0.0017 |

- **F**: green by 1 / 2 / 3 / 4 / 5 / 6 approaches 23.95 / 8.82 / 8.04 / 8.58 / 6.97 / 1.55 mm² (any 57.91; iteration 0:
  25.02); red by any 196.82 mm²; conflict 1.31 mm² (iteration 0: 0.13).
- **Agreement** of the top 1 % falls (A ∩ E 0.389, D ∩ E 0.383, A ∩ D 0.335; D1 ∩ E 0.532, D ∩ D1 0.470): the fine-tunes
  move apart.
- **D1@it1's thresholds do not carry over.** D1's green (≥ 0.785) and red (≤ 0.245) were set on its stored model; the
  fine-tune moves its 20-view mean toward the middle, so almost nothing clears them (green 2.43 mm², red 0.1 mm²) while
  its share above 0.5 rises as the others' does. Its labels after a fine-tune need thresholds measured again.
- **Reading these numbers.** One round of labels on one sheet multiplies the certain ink of A, B and D by 2.5–3 on a
  sheet nothing was trained on, and the share above 0.5 rises with it: green area alone is not evidence (a fine-tune can learn
  "ink is common here"). Each single fine-tune's label-free cut falls toward 0, because its depth-reversed reading rises
  too. The judgement is the held-out sheet's image against iteration 0 and against the depth-reversed control, in rows
  along the fibres ([`../supplementary/figures/pherc0211_iterations.png`](../supplementary/figures/pherc0211_iterations.png)).

On the training sheet itself (`iteration_1/training_site1s2/`, the fit to its own labels, not generalisation): A@it1
0.267 above 0.5 / 44.99 mm² certain; B@it1 0.288 / 34.10; D@it1 0.242 / 35.01; D1@it1 0.220 / 0.85; E 0.230 / 32.45.

## The held-out evidence

- No label of QX58 trained any model here; iteration 1's only labels are on site1s2.
- A, B, D and D1 never saw PHerc0211 in training. **C's label-free pretraining included PHerc0211's CT** (one of its 41
  volumes; no labels; part of QX58's papyrus may lie in its crops), so C and every reading that averages C (E) carry that
  exposure.
- Every approach read both sheets in both depth orders in iterations 0 and 1 (the depth-reversed reading is the decoy;
  its maps are stored beside the forward ones; `jobs/` lists the directions).

## Records here

| Path | What |
|---|---|
| `sheets/` | the two meshes (tifxyz with their flattening) and their READMEs / checksums |
| `samples/PHerc0211/` | the sample the iterations ran as (`sheets.json`, `pipeline.yaml`, `scroll_axis.json`) |
| `renders/<sheet>/` | the render's small files: `ct_surface.png`, `ct_max.png`, `valid.png`, `render.json` (the 33-layer `surface.zarr` is remade from the open CT by `ink-iter render`) |
| `iteration_0/`, `iteration_1/` | `report.md`; per sheet (`validation_QX58/`, `training_site1s2/`) `<short>__approaches.json` (every number above), `__prediction.json`, `__tta.json`, `views/` (each approach's reading record), `tta/` (A–D's 20-view records, iteration 0) |
| `iteration_1/labels/`, `iteration_1/fine_tune_runs/` | the labels as drawn and as trained; the four fine-tunes' records |
| `jobs/` | the inference jobs (models, views, directions, sheets) |
| `state.json`, `LINEAGE.md` | the pipeline's record of both iterations (labels, fine-tunes, settings) and their lineage |

The maps themselves (each approach's and E's probability, forward and depth-reversed; D1's 20 views; A–D's 20 views of
iteration 0) are not published: the commands below make them again (both iterations took about two hours on two T4
GPUs). The four fine-tunes' weights are in the Hugging Face model repository, `pherc0211/iteration_1/fine_tune_runs/`.

## Reproduce

```bash
# from ink_detection_iteration/, after RUNBOOK.md steps 1-2 ($D: this repository)
mkdir -p iterations/Custom/PHerc0211 && cp $D/pherc0211/samples/PHerc0211/* iterations/Custom/PHerc0211/
cp -r $D/pherc0211/sheets/validation_site3s1_QX58/PHerc0211_20250821151803_site3_sheet1_QX58.tifxyz iterations/Custom/PHerc0211/
cp -r $D/pherc0211/sheets/training_site1s2_sel_v3final/PHerc0211_20250821151803_site1_sheet2_sel_v3final_flatboi.tifxyz iterations/Custom/PHerc0211/
python scripts/custom_sample.py iterations/Custom/PHerc0211/sheets.json
ink-iter start PHerc0211 --holdout site3s1_QX58        # render from the open CT + iteration 0 (A-E, D1, F)
ink-iter tta PHerc0211 --iteration 0                   # A-D through 20 views
# the drawing: $D/pherc0211/iteration_1/labels/site1s2_sel_v3final/site1s2_sel_v3final__labels_drawn.png ->
#   iterations/Custom/PHerc0211/latest/training/PHerc0211_20250821151803_site1_sheet2_sel_v3final/site1s2_sel_v3final__draw.png
TTA="--tta-labels --tta-from 0 --tta-ink-views 2 --tta-red-panels 2"
ink-iter labels PHerc0211 $TTA
ink-iter next PHerc0211 --model D --steps 250 --batch 8 $TTA --drawn-weight 4 --max-ink-share 0
python development/add_fine_tune.py PHerc0211 B --steps 1000
python development/add_fine_tune.py PHerc0211 A --steps 250 --batch 8
python development/add_fine_tune.py PHerc0211 D1 --steps 250 --batch 8
# or read the delivered weights: ink-iter experiment PHerc0211 --name it1_D --model D --checkpoint <run>/run/ckpt_000500_weights.pth
```
