# PHerc0211 — iteration 1

Written 2026-11-28T08:51:25+00:00.

## How this iteration was made

- **The models:** D, B, A, D1: D from D as stored (`ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth`); B from B as stored (`ink9um_all1-p128/ckpt_035000.pth`); A from A as stored (`ink9um_all1-w256/A_ckpt_035000.pth`); D1 from D1 as stored (`ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth`); fine-tuned D 500, B 1000, A 500, D1 500 steps on the same labels -> `ink_detection_iteration/runs/PHerc0211/iter_01_D_w4_tta00v2r2_ink9um/run/ckpt_000500.pth`, `ink_detection_iteration/runs/PHerc0211/iter_01_DB_w4_tta00v2r2_B_ink9um/run/ckpt_001000.pth`, `ink_detection_iteration/runs/PHerc0211/iter_01_DBA_w4_tta00v2r2_A_ink9um/run/ckpt_000500.pth`, `ink_detection_iteration/runs/PHerc0211/iter_01_DBAD1_w4_tta00v2r2_D1_ink9um/run/ckpt_000500.pth`.
- **Labels** (the training sheets only; the held-out sheet, site3s1_QX58, is never labelled): drawings: marked up to iteration 0, weight 4; automatic labels: from iteration 0's 20-view readings (docs/METHOD.md §6.2): ink where ≥ 2 of the views (A-D x 20) are green; no ink where ≥ 2 of the 5 panels are red, outside the edge / hole margin, up to 3 x the ink per sheet, the shortfall from the other sheets' spare. As used, per sheet: `labels/<sheet>/` (`__labels_used.png`: ink green, no ink red, ignored dimmed; `__labels.json`; `__labels_drawn.png`).
- **Every iteration:** `../LINEAGE.md`.

## The fine-tunes

D: `ink_detection_iteration/runs/PHerc0211/iter_01_D_w4_tta00v2r2_ink9um/run/ckpt_000500.pth` — from `$INK_MODELS/ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth`, 500 steps of 8 windows (= 250 x 16 windows; learning rate square root (AdamW), weight average 0.994987 and warm-up 200 steps scaled to the batch) (123.36 mm² supervised, 49.66 mm² of it ink; adamw at 4.242640687119285e-05, `spatial_only` augmentation, weight average 0.99498743710662 starting from the loaded weights). Your marks (54.23 mm²) weigh 4 x an automatic label in the loss (their share of the loss weight on their sheets: site1s2_sel_v3final 76%). The iteration's labels (below), every labelled training sheet. Training loss 0.517 -> 0.498.

B: `ink_detection_iteration/runs/PHerc0211/iter_01_DB_w4_tta00v2r2_B_ink9um/run/ckpt_001000.pth` — from `$INK_MODELS/ink9um_all1-p128/ckpt_035000.pth`, 1000 steps of 16 windows (warm-up 100 steps) (123.36 mm² supervised, 49.66 mm² of it ink; sgd (the official recipe's) at 0.002, `spatial_only` augmentation, weight average 0.99 starting from the loaded weights). Your marks (54.23 mm²) weigh 4 x an automatic label in the loss (their share of the loss weight on their sheets: site1s2_sel_v3final 76%). The iteration's labels (below), every labelled training sheet. Training loss 0.575 -> 0.505.

A: `ink_detection_iteration/runs/PHerc0211/iter_01_DBA_w4_tta00v2r2_A_ink9um/run/ckpt_000500.pth` — from `$INK_MODELS/ink9um_all1-w256/A_ckpt_035000.pth`, 500 steps of 8 windows (= 250 x 16 windows; learning rate linear (SGD), weight average 0.994987 and warm-up 200 steps scaled to the batch) (123.36 mm² supervised, 49.66 mm² of it ink; sgd (the official recipe's) at 0.001, `spatial_only` augmentation, weight average 0.99498743710662 starting from the loaded weights). Your marks (54.23 mm²) weigh 4 x an automatic label in the loss (their share of the loss weight on their sheets: site1s2_sel_v3final 76%). The iteration's labels (below), every labelled training sheet. Training loss 0.502 -> 0.484.

D1: `ink_detection_iteration/runs/PHerc0211/iter_01_DBAD1_w4_tta00v2r2_D1_ink9um/run/ckpt_000500.pth` — from `$INK_MODELS/ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth`, 500 steps of 8 windows (= 250 x 16 windows; learning rate square root (AdamW), weight average 0.994987 and warm-up 200 steps scaled to the batch) (123.36 mm² supervised, 49.66 mm² of it ink; adamw at 4.242640687119285e-05, `curated` augmentation with D1's geometric / contact / ink augmentation `default`, weight average 0.99498743710662 starting from the loaded weights). Your marks (54.23 mm²) weigh 4 x an automatic label in the loss (their share of the loss weight on their sheets: site1s2_sel_v3final 76%). The iteration's labels (below), every labelled training sheet. Training loss 0.541 -> 0.533.

Automatic labels: tta (docs/METHOD.md, "Labels").

| training sheet | ink: partial / whole letters / automatic / an earlier iteration's labels (mm²) | no ink: red / letter boxes / automatic / an earlier iteration's labels (mm²) | ignored around partial strokes (mm²) | strokes | marks in the guard zone (mm²) |
|---|---|---|---|---|---|
| site1s2_sel_v3final | 12.386 / 16.811 / 20.466 / 0 | 11.832 / 13.2 / 48.67 / 0 | 39.062 | 79 | 0.0 |

The split:

| split | sheet | part | labelable | folder |
|---|---|---|---|---|
| validation | site3s1_QX58 | 603 mm² | – | `validation/PHerc0211_20250821151803_site3_sheet1_QX58/` |
| training | site1s2_sel_v3final | 416 mm² | 416 mm² labelable | `training/PHerc0211_20250821151803_site1_sheet2_sel_v3final/` |

The map per sheet of this iteration's model, D (`__prediction.png`; the model's probability p shown as (p - 0.25) / 0.5: black at 0.25 and below (the no-ink target of the 9 µm recipe, label smoothing 0.5), white at 0.75 and above (the ink target), mid-gray at 0.5; the same scale in every iteration):

| split | sheet | model of iteration | mean probability | share above 0.5 |
|---|---|---|---|---|
| validation | site3s1_QX58 | 1 | 0.3566 | 0.1953 |
| training | site1s2_sel_v3final | 1 | 0.3791 | 0.2406 |

The approaches, each beside its rules: 2 per row, 3 rows, in `<split>/<sheet>/<short>__compare.jpg` (0.25 image pixels per voxel along each side; also in latest/). Per approach: its map | its rules on the CT surface.

- **A: 256 px, 9 µm all1-w256, ckpt 35k, plain + 180°**: `ink9um_all1-w256/A_ckpt_035000.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rot180. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.75 green (almost certainly ink), at or above 0.6 orange (very likely); at most 0.28 everywhere within ± 0.27 mm red (almost certainly not ink).
- **B: 128 px, 9 µm all1-p128, ckpt 35k, plain + 180°**: `ink9um_all1-p128/ckpt_035000.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rot180. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.743 green (almost certainly ink), at or above 0.6 orange (very likely); at most 0.307 everywhere within ± 0.27 mm red (almost certainly not ink).
- **C: 256 px pretrained, 9 µm all1-w256-pt1, avg 20k-30k, 180° + vertical flip**: `ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views rot180, flipy. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.765 green (almost certainly ink), at or above 0.665 orange (very likely); at most 0.27 everywhere within ± 0.27 mm red (almost certainly not ink).
- **D: 1667 network, 9 µm all1-r3d50, greedy 5k+20k+25k, plain + depth ×1.25 + 180°**: `ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rs1.25_0.8, rot180. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.75 green (almost certainly ink), at or above 0.615 orange (very likely); at most 0.26 everywhere within ± 0.27 mm red (almost certainly not ink).
- **E: mean of A (iteration 1), B (iteration 1), C (as stored), D (iteration 1)**: no model of its own: the mean of A, B, C, D's probabilities, each from its newest maps up to this iteration (A of iteration 1, B of iteration 1, C as stored, D of iteration 1), forward and depth-reversed; views mean. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.7 green (almost certainly ink), at or above 0.6 orange (very likely); at most 0.3 everywhere within ± 0.27 mm red (almost certainly not ink).
- **D1: 1667 network + geometric augmentation, avg 20k-25k, mean of 20 views**: `ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rot90, rot180, rot270, flipx, flipy, transpose, transverse, xy0.8, xy0.9, xy1.15, xy1.3, rs1.25_0.8, rs0.85_1, rs1.15_1, dz-2, dz-1, dz1, dz2, blur0.8. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.785 green (almost certainly ink), at or above 0.625 orange (very likely); at most 0.245 everywhere within ± 0.27 mm red (almost certainly not ink).

How each approach's thresholds were set, and what they mark on labelled data: docs/METRICS.md §5. An approach without rules of its own would be shown with A's. Pointers for iteration, not a claim. Each map panel is its within-sheet rank (black up to the sheet's median, white in its top 0.5 %), so the maps mark the same share of the sheet. Cut: the approach's label-free cut at nominal decoy FDR 0.01 (its depth-reversed reading as decoy), the share of the sheet above it. Top-1 % overlap: of one approach's top 1 % of the sheet, the share also in the other's (chance 0.01).

| split | sheet | A: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | B: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | C: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | D: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | E: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | D1: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | A ∩ B | A ∩ C | A ∩ D | A ∩ E | A ∩ D1 | B ∩ C | B ∩ D | B ∩ E | B ∩ D1 | C ∩ D | C ∩ E | C ∩ D1 | D ∩ E | D ∩ D1 | E ∩ D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | site3s1_QX58 | 0.207 / 0.0000 / 39.17 / 85.49 / 0.114 | 0.200 / 0.0033 / 25.54 / 76.77 / 0.120 | 0.133 / 0.0026 / 11.91 / 34.23 / 0.057 | 0.196 / 0.0004 / 35.64 / 79.30 / 0.185 | 0.159 / 0.0128 / 29.48 / 56.12 / 0.143 | 0.193 / 0.0017 / 2.43 / 71.34 / 0.000 | 0.290 | 0.199 | 0.335 | 0.389 | 0.282 | 0.302 | 0.265 | 0.508 | 0.301 | 0.207 | 0.599 | 0.387 | 0.383 | 0.470 | 0.532 |
| training | site1s2_sel_v3final | 0.267 / 0.0000 / 44.99 / 85.47 / 0.127 | 0.287 / 0.0004 / 34.10 / 84.81 / 0.084 | 0.178 / 0.0186 / 8.17 / 29.60 / 0.033 | 0.242 / 0.0008 / 35.01 / 73.76 / 0.173 | 0.230 / 0.0298 / 32.45 / 62.77 / 0.129 | 0.220 / 0.0069 / 0.85 / 60.78 / 0.001 | 0.140 | 0.119 | 0.267 | 0.238 | 0.206 | 0.183 | 0.162 | 0.343 | 0.225 | 0.222 | 0.599 | 0.382 | 0.407 | 0.385 | 0.448 |

F, the grid's last panel: the green (almost certainly ink) and red (almost certainly not ink) of A, B, C, D, E, D1 added up, each pixel coloured by how many approaches mark it (light: one ... dark: all), magenta where some mark it green and others red. Where they agree and where they conflict; not a reading of its own, never drawn on.

| split | sheet | green by 1 / ... / 6 (mm²) | green: any / sum (mm²) | red by 1 / ... / 6 (mm²) | red: any (mm²) | green by some, red by others (mm²) |
|---|---|---|---|---|---|---|
| validation | site3s1_QX58 | 23.95 / 8.82 / 8.04 / 8.57 / 6.97 / 1.55 | 57.91 / 144.17 | 100.52 / 42.19 / 31.98 / 17.41 / 4.73 / 0.00 | 196.81 | 1.31 |
| training | site1s2_sel_v3final | 18.52 / 9.88 / 9.88 / 12.56 / 6.86 / 0.52 | 58.22 / 155.57 | 53.55 / 23.45 / 18.76 / 13.47 / 3.07 / 0.17 | 112.47 | 0.41 |
