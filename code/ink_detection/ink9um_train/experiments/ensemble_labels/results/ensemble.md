# Ensembles of A, B, C and D for the automatic labels (depth 0, leave one scroll out)

Every item is scored by the combiner and thresholds of the fold that left its scroll out. *Correct / wrong* = of the pixels a label marks, the share right and wrong (100 %); *fringe* = wrong marks within 0.1 mm of labelled ink; *covers* = the share of all labelled ink (red: no-ink) the label marks correctly. Thresholds: the loosest at which each label is at least as pure as A's on the fold's training scrolls (no threshold = the label marks nothing).

## All 8 items

| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red covers % of the no-ink | ink found at FPR 0.5 % (− A ± paired SE) | green mm² / the decoy's green mm² |
|---|---|---|---|---|---|---|---|---|---|---|
| A alone (production rules) | 98.6 / 1.4 | 0.9 / 0.5 (0.2) | 29.8 | 82.6 / 17.4 | 10.8 / 6.6 (3.3) | 31.3 | 99.62 / 0.38 | 22.2 | 0.323 | 79.7 / 4.61 |
| mean of A–D, raw tiers | 96.9 / 3.1 | 2.6 / 0.5 (0.2) | 44.7 | 75.7 / 24.3 | 17.8 / 6.6 (2.3) | 21.6 | 99.80 / 0.20 | 26.2 | 0.364 (+0.041 ± 0.018) | 120.3 / 2.19 |
| mean of A–D, A's rule structure | 97.1 / 2.9 | 2.3 / 0.6 (0.2) | 45.1 | 75.4 / 24.6 | 18.2 / 6.4 (2.2) | 21.1 | 99.78 / 0.22 | 32.4 | 0.364 (+0.041 ± 0.018) | 120.4 / 2.34 |
| learned linear, raw tiers | 97.2 / 2.8 | 2.3 / 0.5 (0.2) | 42.1 | 77.9 / 22.1 | 15.9 / 6.2 (2.0) | 22.0 | 100.00 / 0.00 | 0.2 | 0.368 (+0.045 ± 0.016) | 112.5 / 1.92 |
| learned linear, A's rule structure | 97.6 / 2.4 | 1.9 / 0.6 (0.2) | 42.2 | 78.7 / 21.3 | 15.4 / 5.9 (1.9) | 21.1 | 99.03 / 0.97 | 5.6 | 0.368 (+0.045 ± 0.016) | 111.9 / 2.56 |
| learned conv net, raw tiers | 87.3 / 12.7 | 1.9 / 10.8 (6.6) | 9.6 | 82.9 / 17.1 | 5.6 / 11.6 (6.6) | 27.4 | – / – | 0.0 | 0.199 (-0.124 ± 0.028) | 29.8 / 9.03 |
| learned conv net, A's rule structure | 90.7 / 9.3 | 1.5 / 7.8 (4.6) | 5.6 | 83.5 / 16.5 | 5.0 / 11.5 (6.6) | 38.3 | 91.23 / 8.77 | 0.7 | 0.199 (-0.124 ± 0.028) | 16.9 / 4.81 |

## Fragment 6 (test_frag6)

| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red covers % of the no-ink | ink found at FPR 0.5 % (item mean) |
|---|---|---|---|---|---|---|---|---|---|
| A alone (production rules) | 97.9 / 2.1 | 2.1 / 0.1 (0.0) | 12.1 | 82.6 / 17.4 | 10.8 / 6.6 (4.6) | 33.3 | 99.52 / 0.48 | 22.1 | 0.359 |
| mean of A–D, raw tiers | 95.0 / 5.0 | 4.7 / 0.3 (0.1) | 23.6 | 76.6 / 23.4 | 14.7 / 8.7 (5.5) | 24.2 | 99.80 / 0.20 | 24.6 | 0.349 |
| mean of A–D, A's rule structure | 95.4 / 4.6 | 4.3 / 0.3 (0.1) | 23.5 | 77.5 / 22.5 | 14.2 / 8.3 (5.3) | 22.9 | 99.76 / 0.24 | 38.9 | 0.349 |
| learned linear, raw tiers | 95.6 / 4.4 | 4.2 / 0.2 (0.0) | 20.8 | 79.0 / 21.0 | 13.6 / 7.4 (4.6) | 23.6 | 100.00 / 0.00 | 0.2 | 0.355 |
| learned linear, A's rule structure | 96.4 / 3.6 | 3.5 / 0.1 (0.0) | 21.3 | 80.4 / 19.6 | 12.5 / 7.0 (4.5) | 20.9 | 99.84 / 0.16 | 11.5 | 0.355 |
| learned conv net, raw tiers | 95.0 / 5.0 | 1.1 / 3.9 (3.1) | 7.2 | 73.8 / 26.2 | 8.8 / 17.4 (12.9) | 29.8 | – / – | 0.0 | 0.249 |
| learned conv net, A's rule structure | 98.7 / 1.3 | 0.2 / 1.1 (1.0) | 2.7 | 74.8 / 25.2 | 7.8 / 17.4 (12.9) | 34.8 | – / – | 0.0 | 0.249 |

## PHerc0139 (test_region_pherc0139-w016, test_block_pherc0139-w016-c936)

| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red covers % of the no-ink | ink found at FPR 0.5 % (item mean) |
|---|---|---|---|---|---|---|---|---|---|
| A alone (production rules) | 95.0 / 5.0 | 4.2 / 0.7 (0.0) | 23.9 | 70.7 / 29.3 | 24.2 / 5.1 (0.0) | 30.5 | 100.00 / 0.00 | 14.9 | 0.241 |
| mean of A–D, raw tiers | 88.1 / 11.9 | 10.8 / 1.1 (0.0) | 28.7 | 73.2 / 26.8 | 23.7 / 3.1 (0.0) | 13.8 | 100.00 / 0.00 | 28.5 | 0.238 |
| mean of A–D, A's rule structure | 88.8 / 11.2 | 10.0 / 1.2 (0.0) | 28.7 | 72.3 / 27.7 | 24.4 / 3.3 (0.0) | 14.3 | 100.00 / 0.00 | 21.2 | 0.238 |
| learned linear, raw tiers | 89.1 / 10.9 | 10.0 / 0.9 (0.0) | 34.7 | 67.8 / 32.2 | 27.9 / 4.3 (0.0) | 16.4 | 100.00 / 0.00 | 0.0 | 0.254 |
| learned linear, A's rule structure | 90.3 / 9.7 | 8.8 / 0.9 (0.0) | 35.4 | 66.3 / 33.7 | 28.6 / 5.2 (0.0) | 16.7 | 100.00 / 0.00 | 3.2 | 0.254 |
| learned conv net, raw tiers | 97.4 / 2.6 | 2.6 / 0.0 (0.0) | 6.4 | 69.6 / 30.4 | 17.9 / 12.5 (4.8) | 55.1 | – / – | 0.0 | 0.287 |
| learned conv net, A's rule structure | 99.7 / 0.3 | 0.3 / 0.0 (0.0) | 3.0 | 70.0 / 30.0 | 17.6 / 12.4 (4.6) | 59.3 | 90.02 / 9.98 | 16.8 | 0.287 |

## PHerc0814 (test_region_pherc0814-46527, test_block_pherc0814-46527-c936)

| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red covers % of the no-ink | ink found at FPR 0.5 % (item mean) |
|---|---|---|---|---|---|---|---|---|---|
| A alone (production rules) | 94.0 / 6.0 | 3.2 / 2.9 (0.0) | 28.4 | 71.3 / 28.7 | 9.5 / 19.2 (0.0) | 15.2 | 100.00 / 0.00 | 9.6 | 0.275 |
| mean of A–D, raw tiers | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 29.3 | 84.6 / 15.4 | 9.3 / 6.1 (0.0) | 15.2 | 98.79 / 1.21 | 34.6 | 0.410 |
| mean of A–D, A's rule structure | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 28.9 | 85.3 / 14.7 | 8.9 / 5.8 (0.0) | 15.5 | 95.84 / 4.16 | 27.1 | 0.410 |
| learned linear, raw tiers | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 16.3 | 83.2 / 16.8 | 9.4 / 7.4 (0.0) | 33.3 | 100.00 / 0.00 | 7.0 | 0.405 |
| learned linear, A's rule structure | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 16.2 | 83.2 / 16.8 | 9.9 / 6.9 (0.0) | 33.5 | 91.64 / 8.36 | 32.7 | 0.405 |
| learned conv net, raw tiers | 97.0 / 3.0 | 1.6 / 1.3 (0.0) | 13.0 | 75.4 / 24.6 | 7.0 / 17.6 (0.0) | 27.2 | – / – | 0.0 | 0.165 |
| learned conv net, A's rule structure | 98.3 / 1.7 | 1.5 / 0.2 (0.0) | 9.2 | 76.9 / 23.1 | 6.3 / 16.8 (0.0) | 31.6 | 92.90 / 7.10 | 17.7 | 0.165 |

## PHerc1667 (test_region_pherc1667-w029)

| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red covers % of the no-ink | ink found at FPR 0.5 % (item mean) |
|---|---|---|---|---|---|---|---|---|---|
| A alone (production rules) | 91.2 / 8.8 | 6.7 / 2.1 (0.0) | 21.0 | 63.7 / 36.3 | 12.8 / 23.5 (5.6) | 25.9 | 100.00 / 0.00 | 21.4 | 0.176 |
| mean of A–D, raw tiers | 85.4 / 14.6 | 9.8 / 4.8 (0.0) | 26.9 | 60.5 / 39.5 | 16.3 / 23.2 (0.0) | 9.1 | 99.65 / 0.35 | 33.6 | 0.171 |
| mean of A–D, A's rule structure | 84.9 / 15.1 | 10.0 / 5.1 (0.0) | 28.0 | 58.6 / 41.4 | 16.5 / 24.9 (0.0) | 8.6 | 100.00 / 0.00 | 25.2 | 0.171 |
| learned linear, raw tiers | 87.0 / 13.0 | 9.4 / 3.6 (0.0) | 23.6 | 58.7 / 41.3 | 14.7 / 26.6 (1.9) | 13.4 | 100.00 / 0.00 | 0.0 | 0.188 |
| learned linear, A's rule structure | 84.9 / 15.1 | 10.5 / 4.5 (0.0) | 26.4 | 54.5 / 45.5 | 13.5 / 32.1 (2.7) | 10.3 | 100.00 / 0.00 | 1.3 | 0.188 |
| learned conv net, raw tiers | 99.1 / 0.9 | 0.0 / 0.9 (0.0) | 0.8 | 64.5 / 35.5 | 10.9 / 24.6 (7.6) | 41.1 | – / – | 0.0 | 0.063 |
| learned conv net, A's rule structure | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 0.3 | 63.9 / 36.1 | 10.8 / 25.2 (7.8) | 42.1 | – / – | 0.0 | 0.063 |

## Paris 4 w02 (sent_w02_fine, sent_w02_dls)

| combiner | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red covers % of the no-ink | ink found at FPR 0.5 % (item mean) |
|---|---|---|---|---|---|---|---|---|---|
| A alone (production rules) | 99.1 / 0.9 | 0.5 / 0.4 (0.3) | 33.9 | 84.1 / 15.9 | 10.3 / 5.6 (3.2) | 31.9 | 99.64 / 0.36 | 22.8 | 0.510 |
| mean of A–D, raw tiers | 97.4 / 2.6 | 2.1 / 0.4 (0.2) | 51.0 | 75.5 / 24.5 | 18.6 / 5.9 (1.7) | 22.1 | 99.83 / 0.17 | 26.4 | 0.548 |
| mean of A–D, A's rule structure | 97.7 / 2.3 | 1.8 / 0.5 (0.3) | 51.4 | 75.1 / 24.9 | 19.2 / 5.8 (1.7) | 21.7 | 99.87 / 0.13 | 30.1 | 0.548 |
| learned linear, raw tiers | 97.8 / 2.2 | 1.8 / 0.4 (0.2) | 48.5 | 78.1 / 21.9 | 16.5 / 5.3 (1.7) | 21.7 | 100.00 / 0.00 | 0.0 | 0.542 |
| learned linear, A's rule structure | 98.1 / 1.9 | 1.4 / 0.5 (0.3) | 48.4 | 79.1 / 20.9 | 15.9 / 5.0 (1.6) | 21.1 | 100.00 / 0.00 | 2.3 | 0.542 |
| learned conv net, raw tiers | 85.6 / 14.4 | 2.0 / 12.4 (7.6) | 10.4 | 88.7 / 11.3 | 3.0 / 8.4 (5.3) | 25.4 | – / – | 0.0 | 0.188 |
| learned conv net, A's rule structure | 89.4 / 10.6 | 1.6 / 9.0 (5.3) | 6.3 | 87.6 / 12.4 | 3.2 / 9.2 (5.6) | 38.5 | – / – | 0.0 | 0.188 |

## Thresholds per fold (green / orange / red; −1 = no red threshold reached the target)

| held out | A's purity targets: green / orange band / red | mean+raw | mean+rules | linear+raw | linear+rules | conv+raw | conv+rules |
|---|---|---|---|---|---|---|---|
| Fragment 6 | 95.04 / 72.35 / 99.879 % | 0.691 / 0.571 / 0.258 | 0.679 / 0.569 / 0.304 | 0.902 / 0.697 / 0.036 | 0.877 / 0.690 / 0.067 | 0.999 / 0.879 / -1.000 | 0.999 / 0.797 / -1.000 |
| PHerc0139 | 95.21 / 74.41 / 99.737 % | 0.673 / 0.610 / 0.260 | 0.664 / 0.600 / 0.307 | 0.873 / 0.751 / 0.030 | 0.849 / 0.715 / 0.058 | 0.999 / 0.549 / -1.000 | 0.999 / 0.510 / 0.005 |
| PHerc0814 | 95.84 / 74.05 / 99.759 % | 0.725 / 0.570 / 0.264 | 0.716 / 0.565 / 0.326 | 0.958 / 0.372 / 0.021 | 0.954 / 0.383 / 0.087 | 0.999 / 0.825 / -1.000 | 0.999 / 0.739 / 0.008 |
| PHerc1667 | 95.96 / 76.42 / 99.713 % | 0.677 / 0.599 / 0.262 | 0.663 / 0.591 / 0.307 | 0.887 / 0.687 / 0.027 | 0.850 / 0.665 / 0.055 | 0.999 / 0.497 / -1.000 | 0.999 / 0.479 / -1.000 |
| Paris 4 w02 | 93.84 / 70.55 / 99.824 % | 0.689 / 0.555 / 0.259 | 0.677 / 0.552 / 0.304 | 0.885 / 0.653 / 0.030 | 0.862 / 0.644 / 0.054 | 0.999 / 0.966 / -1.000 | 0.999 / 0.852 / -1.000 |
