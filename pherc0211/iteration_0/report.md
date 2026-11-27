# PHerc0211 — iteration 0

Written 2026-11-28T07:20:11+00:00.

Every model as stored, no labels of this scroll.

The split:

| split | sheet | part | labelable | folder |
|---|---|---|---|---|
| validation | site3s1_QX58 | 603 mm² | – | `validation/PHerc0211_20250821151803_site3_sheet1_QX58/` |
| training | site1s2_sel_v3final | 416 mm² | 416 mm² labelable | `training/PHerc0211_20250821151803_site1_sheet2_sel_v3final/` |

The map per sheet of this iteration's model, A (`__prediction.png`; the model's probability p shown as (p - 0.25) / 0.5: black at 0.25 and below (the no-ink target of the 9 µm recipe, label smoothing 0.5), white at 0.75 and above (the ink target), mid-gray at 0.5; the same scale in every iteration):

| split | sheet | model of iteration | mean probability | share above 0.5 |
|---|---|---|---|---|
| validation | site3s1_QX58 | 0 | 0.3332 | 0.1043 |
| training | site1s2_sel_v3final | 0 | 0.3508 | 0.1273 |

The approaches, each beside its rules: 2 per row, 3 rows, in `<split>/<sheet>/<short>__compare.jpg` (0.25 image pixels per voxel along each side; also in latest/). Per approach: its map | its rules on the CT surface.

- **A: 256 px, 9 µm all1-w256, ckpt 35k, plain + 180°**: `ink9um_all1-w256/A_ckpt_035000.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rot180. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.75 green (almost certainly ink), at or above 0.6 orange (very likely); at most 0.28 everywhere within ± 0.27 mm red (almost certainly not ink).
- **B: 128 px, 9 µm all1-p128, ckpt 35k, plain + 180°**: `ink9um_all1-p128/ckpt_035000.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rot180. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.743 green (almost certainly ink), at or above 0.6 orange (very likely); at most 0.307 everywhere within ± 0.27 mm red (almost certainly not ink).
- **C: 256 px pretrained, 9 µm all1-w256-pt1, avg 20k-30k, 180° + vertical flip**: `ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views rot180, flipy. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.765 green (almost certainly ink), at or above 0.665 orange (very likely); at most 0.27 everywhere within ± 0.27 mm red (almost certainly not ink).
- **D: 1667 network, 9 µm all1-r3d50, greedy 5k+20k+25k, plain + depth ×1.25 + 180°**: `ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rs1.25_0.8, rot180. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.75 green (almost certainly ink), at or above 0.615 orange (very likely); at most 0.26 everywhere within ± 0.27 mm red (almost certainly not ink).
- **E: mean of A, B, C, D (as stored)**: no model of its own: the mean of A, B, C, D's probabilities, each from its newest maps up to this iteration (A as stored, B as stored, C as stored, D as stored), forward and depth-reversed; views mean. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.7 green (almost certainly ink), at or above 0.6 orange (very likely); at most 0.3 everywhere within ± 0.27 mm red (almost certainly not ink).
- **D1: 1667 network + geometric augmentation, avg 20k-25k, mean of 20 views**: `ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth` (its newest maps up to this iteration: its fine-tune where one was made, else as stored), each view forward and depth-reversed; views base, rot90, rot180, rot270, flipx, flipy, transpose, transverse, xy0.8, xy0.9, xy1.15, xy1.3, rs1.25_0.8, rs0.85_1, rs1.15_1, dz-2, dz-1, dz1, dz2, blur0.8. Rules: its probability (the mean of its forward views) smoothed 0.05 mm at or above 0.785 green (almost certainly ink), at or above 0.625 orange (very likely); at most 0.245 everywhere within ± 0.27 mm red (almost certainly not ink).

How each approach's thresholds were set, and what they mark on labelled data: docs/METRICS.md §5. An approach without rules of its own would be shown with A's. Pointers for iteration, not a claim. Each map panel is its within-sheet rank (black up to the sheet's median, white in its top 0.5 %), so the maps mark the same share of the sheet. Cut: the approach's label-free cut at nominal decoy FDR 0.01 (its depth-reversed reading as decoy), the share of the sheet above it. Top-1 % overlap: of one approach's top 1 % of the sheet, the share also in the other's (chance 0.01).

| split | sheet | A: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | B: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | C: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | D: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | E: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | D1: share > 0.5 / cut / certain ink (mm²) / very likely (mm²) / no ink (share) | A ∩ B | A ∩ C | A ∩ D | A ∩ E | A ∩ D1 | B ∩ C | B ∩ D | B ∩ E | B ∩ D1 | C ∩ D | C ∩ E | C ∩ D1 | D ∩ E | D ∩ D1 | E ∩ D1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| validation | site3s1_QX58 | 0.105 / 0.0100 / 13.66 / 38.25 / 0.095 | 0.131 / 0.0037 / 8.60 / 39.69 / 0.050 | 0.133 / 0.0026 / 11.91 / 34.23 / 0.057 | 0.122 / 0.0002 / 14.00 / 48.00 / 0.004 | 0.101 / 0.0272 / 15.55 / 33.51 / 0.135 | 0.116 / 0.0100 / 6.07 / 39.78 / 0.114 | 0.556 | 0.510 | 0.443 | 0.753 | 0.503 | 0.571 | 0.407 | 0.697 | 0.478 | 0.402 | 0.636 | 0.410 | 0.538 | 0.552 | 0.563 |
| training | site1s2_sel_v3final | 0.129 / 0.0186 / 8.96 / 30.82 / 0.040 | 0.126 / 0.0125 / 3.70 / 25.33 / 0.030 | 0.178 / 0.0186 / 8.17 / 29.60 / 0.033 | 0.153 / 0.0086 / 8.20 / 35.89 / 0.003 | 0.121 / 0.0211 / 10.84 / 25.10 / 0.081 | 0.132 / 0.0186 / 3.98 / 30.56 / 0.111 | 0.557 | 0.503 | 0.582 | 0.703 | 0.439 | 0.528 | 0.612 | 0.804 | 0.481 | 0.505 | 0.595 | 0.404 | 0.741 | 0.575 | 0.546 |

F, the grid's last panel: the green (almost certainly ink) and red (almost certainly not ink) of A, B, C, D, E, D1 added up, each pixel coloured by how many approaches mark it (light: one ... dark: all), magenta where some mark it green and others red. Where they agree and where they conflict; not a reading of its own, never drawn on.

| split | sheet | green by 1 / ... / 6 (mm²) | green: any / sum (mm²) | red by 1 / ... / 6 (mm²) | red: any (mm²) | green by some, red by others (mm²) |
|---|---|---|---|---|---|---|
| validation | site3s1_QX58 | 8.85 / 4.24 / 3.53 / 2.89 / 2.76 / 2.75 | 25.02 / 69.79 | 84.81 / 41.71 / 18.71 / 9.79 / 2.09 / 0.10 | 157.21 | 0.13 |
| training | site1s2_sel_v3final | 5.24 / 2.80 / 2.45 / 1.88 / 1.75 / 1.56 | 15.68 / 43.85 | 57.68 / 17.29 / 6.61 / 2.27 / 0.49 / 0.07 | 84.42 | 0.00 |
