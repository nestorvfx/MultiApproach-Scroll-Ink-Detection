# Approach A: depth 0 against the viewer's auto depth, item by item

Thresholds: green ≥ 0.75, orange ≥ 0.6 (the approach's probability smoothed 0.05 mm); red: the maximum within ±0.27 mm ≤ 0.28. Auto depth at the orange threshold; ±N presses = ±N × 7.4 µm. Everything on the sentinel's scored pixels (made by `label_detail.py`; the readings and metrics: README.md).

How to read a row:
- **ink found at FPR 0.5 %**: the share of the labelled ink above the threshold that marks 0.5 % of the labelled no-ink (higher = better); for all items, the mean of the items;
- **decoy cut**: the label-free threshold (the reading must beat its depth-reversed self); the share of its marks that are labelled no-ink (at 1 % nominal; higher = the cut is fooled);
- **green / orange**: the automatic ink labels; *ink found* = share (and mm²) of the labelled ink marked; *wrong* = labelled no-ink marked as ink, split by distance to the nearest labelled ink: ≤ 0.1 mm is the stroke's fringe (partly the hand-traced label's own edge), > 0.5 mm is ink where no stroke is near;
- **red**: the automatic no-ink labels; *found* = share (and mm²) of the labelled no-ink papyrus marked; *wrong* = labelled ink marked as no-ink, at a stroke's edge (≤ 0.1 mm from no-ink) or inside a stroke.

## Correct and wrong shares of each label

Green = smoothed probability ≥ green; orange band = between orange and green (what the grid shows orange); red as above. *Correct / wrong* = of the pixels the label marks, the share that is right and wrong (they sum to 100 %). *Covers* = the share of all labelled ink (red: of all labelled no-ink) the label marks correctly.

### All 8 items (255.0 mm² labelled ink, 1006.7 mm² labelled no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 98.5 / 1.5 | 1.0 / 0.6 (0.3) | 30.8 | 81.8 / 18.2 | 11.3 / 6.9 (3.4) | 31.2 | 99.67 / 0.33 | 0.26 / 0.06 | 23.6 |
| auto +-2 presses | 97.3 / 2.7 | 1.3 / 1.4 (0.9) | 34.2 | 80.9 / 19.1 | 11.7 / 7.3 (3.5) | 29.7 | 99.54 / 0.46 | 0.34 / 0.12 | 30.6 |
| auto +-4 presses | 96.6 / 3.4 | 1.6 / 1.8 (1.2) | 36.5 | 77.4 / 22.6 | 12.3 / 10.3 (5.1) | 29.1 | 99.39 / 0.61 | 0.44 / 0.16 | 34.3 |
| auto +-8 presses | 90.5 / 9.5 | 2.2 / 7.3 (5.4) | 39.4 | 66.3 / 33.7 | 13.4 / 20.3 (12.0) | 27.6 | 99.06 / 0.94 | 0.61 / 0.33 | 38.3 |
| auto +-16 presses (viewer default) | 73.2 / 26.8 | 3.6 / 23.3 (15.4) | 41.7 | 48.7 / 51.3 | 11.9 / 39.4 (23.2) | 26.6 | 97.16 / 2.84 | 1.66 / 1.17 | 39.5 |
| auto, chosen leaving one scroll out | 99.2 / 0.8 | 0.6 / 0.2 (0.0) | 22.5 | 89.7 / 10.3 | 7.9 / 2.4 (0.6) | 28.1 | 99.47 / 0.53 | 0.39 / 0.15 | 33.5 |

### frag6 (44.7 mm² ink, 342.6 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 97.9 / 2.1 | 2.1 / 0.1 (0.0) | 12.1 | 82.6 / 17.4 | 10.8 / 6.6 (4.6) | 33.3 | 99.52 / 0.48 | 0.35 / 0.13 | 22.1 |
| auto +-2 presses | 97.8 / 2.2 | 1.9 / 0.3 (0.2) | 14.9 | 81.7 / 18.3 | 11.2 / 7.1 (4.8) | 31.2 | 99.41 / 0.59 | 0.40 / 0.19 | 29.7 |
| auto +-4 presses | 97.8 / 2.2 | 1.9 / 0.2 (0.2) | 16.4 | 80.0 / 20.0 | 11.8 / 8.2 (5.3) | 30.2 | 99.29 / 0.71 | 0.48 / 0.23 | 32.6 |
| auto +-8 presses | 97.1 / 2.9 | 2.3 / 0.6 (0.5) | 17.2 | 75.2 / 24.8 | 11.7 / 13.1 (8.8) | 29.5 | 99.42 / 0.58 | 0.39 / 0.19 | 37.3 |
| auto +-16 presses (viewer default) | 56.9 / 43.1 | 2.4 / 40.8 (34.5) | 17.2 | 49.4 / 50.6 | 8.6 / 42.0 (27.6) | 29.0 | 97.75 / 2.25 | 1.34 / 0.91 | 46.6 |
| auto, chosen leaving one scroll out | 98.7 / 1.3 | 1.3 / -0.0 (0.0) | 9.5 | 87.3 / 12.7 | 9.4 / 3.4 (1.8) | 26.7 | 99.41 / 0.59 | 0.40 / 0.19 | 29.8 |

### pherc0139-w016 (3.8 mm² ink, 12.6 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 92.6 / 7.4 | 6.0 / 1.4 (0.0) | 26.2 | 70.8 / 29.2 | 24.7 / 4.5 (0.0) | 27.3 | 100.00 / 0.00 | 0.00 / 0.00 | 13.3 |
| auto +-2 presses | 92.8 / 7.2 | 5.5 / 1.6 (0.0) | 34.5 | 64.9 / 35.1 | 30.4 / 4.7 (0.0) | 22.9 | 100.00 / 0.00 | 0.00 / 0.00 | 22.7 |
| auto +-4 presses | 91.3 / 8.7 | 7.0 / 1.7 (0.0) | 38.0 | 65.1 / 34.9 | 26.8 / 8.1 (0.0) | 29.6 | 100.00 / 0.00 | 0.00 / 0.00 | 32.0 |
| auto +-8 presses | 78.5 / 21.5 | 7.0 / 14.4 (13.0) | 38.7 | 59.6 / 40.4 | 23.9 / 16.4 (6.6) | 28.2 | 100.00 / 0.00 | 0.00 / 0.00 | 33.4 |
| auto +-16 presses (viewer default) | 55.2 / 44.8 | 6.1 / 38.7 (19.5) | 38.5 | 35.7 / 64.3 | 18.0 / 46.3 (21.1) | 28.4 | 100.00 / 0.00 | 0.00 / 0.00 | 20.9 |
| auto, chosen leaving one scroll out | 96.0 / 4.0 | 3.7 / 0.3 (0.0) | 23.2 | 74.5 / 25.5 | 22.7 / 2.9 (0.0) | 25.5 | 100.00 / 0.00 | 0.00 / 0.00 | 22.7 |

### pherc0814-46527 (5.5 mm² ink, 9.3 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 90.4 / 9.6 | 5.1 / 4.5 (0.0) | 34.6 | 63.3 / 36.7 | 9.8 / 26.9 (0.0) | 14.6 | 100.00 / 0.00 | 0.00 / 0.00 | 13.2 |
| auto +-2 presses | 87.4 / 12.6 | 5.3 / 7.3 (0.0) | 38.7 | 64.3 / 35.7 | 10.9 / 24.8 (0.0) | 13.3 | 100.00 / 0.00 | 0.00 / 0.00 | 16.6 |
| auto +-4 presses | 88.0 / 12.0 | 5.1 / 7.0 (0.0) | 40.3 | 61.7 / 38.3 | 12.7 / 25.6 (0.0) | 13.2 | 99.50 / 0.50 | 0.00 / 0.50 | 17.7 |
| auto +-8 presses | 88.3 / 11.7 | 5.2 / 6.5 (0.0) | 42.9 | 53.3 / 46.7 | 17.9 / 28.8 (0.0) | 11.6 | 92.13 / 7.87 | 2.67 / 5.19 | 27.7 |
| auto +-16 presses (viewer default) | 88.2 / 11.8 | 5.3 / 6.5 (0.0) | 43.5 | 49.4 / 50.6 | 20.8 / 29.9 (0.0) | 12.2 | 76.47 / 23.53 | 7.28 / 16.25 | 39.1 |
| auto, chosen leaving one scroll out | 91.5 / 8.5 | 4.4 / 4.1 (0.0) | 31.4 | 71.6 / 28.4 | 8.6 / 19.8 (0.0) | 15.6 | 100.00 / 0.00 | 0.00 / 0.00 | 16.6 |

### pherc1667-w029 (8.1 mm² ink, 27.1 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 91.2 / 8.8 | 6.7 / 2.1 (0.0) | 21.0 | 63.7 / 36.3 | 12.8 / 23.5 (5.6) | 25.9 | 100.00 / 0.00 | 0.00 / 0.00 | 21.4 |
| auto +-2 presses | 88.7 / 11.3 | 8.1 / 3.2 (0.0) | 24.2 | 67.4 / 32.6 | 10.3 / 22.2 (5.9) | 29.9 | 98.86 / 1.14 | 0.80 / 0.34 | 26.4 |
| auto +-4 presses | 90.0 / 10.0 | 7.2 / 2.7 (0.0) | 29.4 | 66.2 / 33.8 | 9.8 / 24.0 (7.0) | 32.5 | 99.17 / 0.83 | 0.76 / 0.07 | 31.1 |
| auto +-8 presses | 81.0 / 19.0 | 5.9 / 13.1 (11.1) | 37.3 | 54.0 / 46.0 | 10.4 / 35.6 (18.1) | 28.0 | 98.75 / 1.25 | 0.81 / 0.45 | 43.0 |
| auto +-16 presses (viewer default) | 77.8 / 22.2 | 6.8 / 15.4 (9.9) | 40.3 | 43.3 / 56.7 | 10.7 / 46.0 (23.0) | 26.5 | 98.73 / 1.27 | 0.82 / 0.45 | 42.4 |
| auto, chosen leaving one scroll out | 91.0 / 9.0 | 7.3 / 1.7 (0.0) | 15.6 | 67.7 / 32.3 | 13.8 / 18.5 (2.3) | 22.2 | 98.83 / 1.17 | 0.80 / 0.37 | 26.4 |

### pherc0139-w016-c936 (3.8 mm² ink, 12.6 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 97.9 / 2.1 | 2.1 / 0.0 (0.0) | 21.8 | 70.7 / 29.3 | 23.7 / 5.5 (0.0) | 33.6 | 100.00 / 0.00 | 0.00 / 0.00 | 16.5 |
| auto +-2 presses | 92.4 / 7.6 | 6.7 / 0.9 (0.0) | 28.9 | 70.2 / 29.8 | 23.4 / 6.3 (0.0) | 26.7 | 99.96 / 0.04 | 0.04 / 0.00 | 25.4 |
| auto +-4 presses | 93.1 / 6.9 | 5.9 / 1.0 (0.0) | 34.1 | 68.0 / 32.0 | 24.7 / 7.3 (0.0) | 25.9 | 98.27 / 1.73 | 1.58 / 0.15 | 31.5 |
| auto +-8 presses | 93.0 / 7.0 | 6.0 / 1.0 (0.0) | 34.3 | 67.3 / 32.7 | 24.8 / 7.8 (0.6) | 24.9 | 98.37 / 1.63 | 1.53 / 0.10 | 47.2 |
| auto +-16 presses (viewer default) | 65.1 / 34.9 | 4.3 / 30.6 (22.8) | 34.6 | 37.7 / 62.3 | 17.2 / 45.1 (23.4) | 26.1 | 99.91 / 0.09 | 0.09 / 0.00 | 17.1 |
| auto, chosen leaving one scroll out | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 5.3 | 85.1 / 14.9 | 14.8 / 0.1 (0.0) | 26.5 | 99.96 / 0.04 | 0.04 / 0.00 | 25.4 |

### pherc0814-46527-c936 (5.3 mm² ink, 8.8 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 22.3 | 80.7 / 19.3 | 9.2 / 10.1 (0.0) | 15.7 | 100.00 / 0.00 | 0.00 / 0.00 | 6.0 |
| auto +-2 presses | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 24.6 | 76.4 / 23.6 | 13.4 / 10.2 (0.0) | 13.9 | 86.57 / 13.43 | 7.41 / 6.02 | 8.8 |
| auto +-4 presses | 97.2 / 2.8 | 2.7 / 0.2 (0.0) | 27.8 | 69.2 / 30.8 | 15.2 / 15.6 (0.0) | 19.5 | 89.77 / 10.23 | 5.90 / 4.33 | 16.1 |
| auto +-8 presses | 96.6 / 3.4 | 3.3 / 0.1 (0.0) | 31.8 | 57.8 / 42.2 | 18.7 / 23.4 (0.6) | 18.0 | 84.84 / 15.16 | 8.59 / 6.57 | 18.5 |
| auto +-16 presses (viewer default) | 96.6 / 3.4 | 3.3 / 0.1 (0.0) | 31.7 | 57.3 / 42.7 | 18.8 / 23.9 (0.5) | 18.1 | 80.31 / 19.69 | 12.44 / 7.25 | 33.1 |
| auto, chosen leaving one scroll out | 100.0 / 0.0 | 0.0 / 0.0 (0.0) | 18.1 | 97.7 / 2.3 | 2.3 / 0.0 (0.0) | 14.5 | 86.57 / 13.43 | 7.41 / 6.02 | 8.8 |

### w02_fine (100.1 mm² ink, 327.7 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 98.8 / 1.2 | 0.6 / 0.6 (0.4) | 46.9 | 80.1 / 19.9 | 13.3 / 6.6 (3.6) | 32.4 | 99.97 / 0.03 | 0.03 / 0.00 | 37.3 |
| auto +-2 presses | 97.4 / 2.6 | 0.8 / 1.8 (1.5) | 50.5 | 79.1 / 20.9 | 13.9 / 7.0 (3.9) | 30.2 | 99.95 / 0.05 | 0.04 / 0.01 | 44.7 |
| auto +-4 presses | 96.4 / 3.6 | 1.1 / 2.5 (2.0) | 53.3 | 73.2 / 26.8 | 14.6 / 12.2 (7.1) | 28.2 | 99.94 / 0.06 | 0.04 / 0.02 | 47.6 |
| auto +-8 presses | 88.2 / 11.8 | 1.9 / 9.9 (7.3) | 57.5 | 58.4 / 41.6 | 16.2 / 25.4 (16.7) | 25.7 | 99.75 / 0.25 | 0.12 / 0.13 | 48.0 |
| auto +-16 presses (viewer default) | 72.4 / 27.6 | 4.0 / 23.6 (15.0) | 61.9 | 41.9 / 58.1 | 14.5 / 43.6 (25.1) | 23.3 | 98.86 / 1.14 | 0.47 / 0.67 | 40.2 |
| auto, chosen leaving one scroll out | 99.9 / 0.1 | 0.1 / 0.0 (0.0) | 36.4 | 90.8 / 9.2 | 8.5 / 0.6 (0.0) | 32.8 | 99.94 / 0.06 | 0.04 / 0.02 | 49.3 |

### w02_dls (83.7 mm² ink, 266.1 mm² no-ink)

| reading | green: correct / wrong % | green wrong: fringe ≤0.1 mm / beyond (>0.5 mm) % | green covers % of the ink | orange band: correct / wrong % | orange wrong: fringe / beyond (>0.5 mm) % | orange covers % of the ink | red: correct / wrong % | red wrong: stroke edge / inside % | red covers % of the no-ink |
|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 99.6 / 0.4 | 0.4 / 0.0 (0.0) | 23.3 | 87.7 / 12.3 | 7.5 / 4.8 (2.8) | 31.5 | 98.69 / 1.31 | 1.16 / 0.14 | 10.6 |
| auto +-2 presses | 99.2 / 0.8 | 0.6 / 0.2 (0.0) | 26.4 | 86.5 / 13.5 | 8.0 / 5.5 (2.5) | 30.9 | 98.75 / 1.25 | 1.06 / 0.19 | 16.4 |
| auto +-4 presses | 99.0 / 1.0 | 0.8 / 0.2 (0.0) | 28.3 | 84.9 / 15.1 | 8.4 / 6.7 (3.3) | 30.9 | 98.46 / 1.54 | 1.22 / 0.33 | 21.8 |
| auto +-8 presses | 96.0 / 4.0 | 1.3 / 2.7 (1.9) | 30.3 | 74.6 / 25.4 | 9.7 / 15.7 (8.5) | 30.5 | 97.67 / 2.33 | 1.64 / 0.69 | 28.0 |
| auto +-16 presses (viewer default) | 80.8 / 19.2 | 2.2 / 17.0 (10.8) | 31.8 | 58.7 / 41.3 | 9.5 / 31.8 (19.9) | 30.7 | 94.97 / 5.03 | 3.52 / 1.51 | 31.5 |
| auto, chosen leaving one scroll out | 99.8 / 0.2 | 0.2 / -0.0 (0.0) | 14.0 | 93.8 / 6.2 | 4.3 / 2.0 (0.6) | 25.7 | 98.46 / 1.54 | 1.22 / 0.33 | 21.8 |

## Detection and areas (green and orange here count every pixel at or above the threshold)

### All 8 items (255.0 mm² labelled ink, 1006.7 mm² labelled no-ink)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.323 | 4.9 % | 30.8 % (78.5) | 1.22 (1.5 %) | 0.78 / 0.18 / 0.05 / 0.20 | 62.0 % (158.2) | 18.90 (10.7 %) | 11.79 / 2.67 / 0.92 / 3.52 | 23.6 % (237.7) | 0.78 (0.3 %): 0.63 / 0.14 |
| auto +-2 presses | 0.305 | 5.2 % | 34.2 % (87.1) | 2.45 (2.7 %) | 1.16 / 0.36 / 0.13 / 0.81 | 63.9 % (162.9) | 20.32 (11.1 %) | 12.15 / 2.99 / 1.10 / 4.08 | 30.6 % (307.6) | 1.43 (0.5 %): 1.06 / 0.37 |
| auto +-4 presses | 0.308 | 3.8 % | 36.5 % (93.2) | 3.27 (3.4 %) | 1.52 / 0.43 / 0.17 / 1.14 | 65.6 % (167.3) | 24.89 (13.0 %) | 13.29 / 3.98 / 1.59 / 6.04 | 34.3 % (344.9) | 2.11 (0.6 %): 1.54 / 0.57 |
| auto +-8 presses | 0.223 | 21.2 % | 39.4 % (100.5) | 10.54 (9.5 %) | 2.39 / 1.14 / 1.05 / 5.96 | 67.0 % (170.9) | 46.31 (21.3 %) | 16.63 / 6.82 / 4.20 / 18.66 | 38.3 % (385.6) | 3.67 (0.9 %): 2.37 / 1.30 |
| auto +-16 presses (viewer default) | 0.102 | 28.9 % | 41.7 % (106.3) | 38.99 (26.8 %) | 5.19 / 4.90 / 6.48 / 22.43 | 68.3 % (174.2) | 110.42 (38.8 %) | 21.79 / 16.23 / 17.67 / 54.72 | 39.5 % (397.8) | 11.61 (2.8 %): 6.81 / 4.80 |
| auto, chosen leaving one scroll out | 0.318 | 6.2 % | 22.5 % (57.4) | 0.45 (0.8 %) | 0.35 / 0.10 / 0.00 / 0.00 | 50.6 % (129.1) | 8.66 (6.3 %) | 6.64 / 1.28 / 0.29 / 0.45 | 33.5 % (337.3) | 1.81 (0.5 %): 1.31 / 0.50 |

## frag6 (Fragment 6; 44.7 mm² ink, 342.6 mm² no-ink, 9.596 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.359 | 4.6 % | 12.1 % (5.4) | 0.12 (2.1 %) | 0.11 / 0.00 / 0.00 / 0.00 | 45.4 % (20.3) | 3.25 (13.8 %) | 2.05 / 0.36 / 0.00 / 0.83 | 22.1 % (75.9) | 0.36 (0.5 %): 0.26 / 0.10 |
| auto +-2 presses | 0.380 | 8.6 % | 14.9 % (6.6) | 0.15 (2.2 %) | 0.13 / 0.00 / 0.00 / 0.01 | 46.0 % (20.6) | 3.26 (13.7 %) | 2.04 / 0.32 / 0.07 / 0.83 | 29.7 % (101.9) | 0.61 (0.6 %): 0.41 / 0.20 |
| auto +-4 presses | 0.377 | 4.9 % | 16.4 % (7.3) | 0.16 (2.2 %) | 0.15 / 0.00 / 0.00 / 0.01 | 46.6 % (20.8) | 3.53 (14.5 %) | 2.13 / 0.42 / 0.07 / 0.91 | 32.6 % (111.7) | 0.80 (0.7 %): 0.54 / 0.26 |
| auto +-8 presses | 0.329 | 3.4 % | 17.2 % (7.7) | 0.23 (2.9 %) | 0.18 / 0.00 / 0.00 / 0.04 | 46.7 % (20.8) | 4.58 (18.0 %) | 2.24 / 0.58 / 0.18 / 1.58 | 37.3 % (127.9) | 0.75 (0.6 %): 0.51 / 0.24 |
| auto +-16 presses (viewer default) | 0.063 | 18.9 % | 17.2 % (7.7) | 5.82 (43.1 %) | 0.32 / 0.32 / 0.53 / 4.66 | 46.2 % (20.6) | 19.13 (48.1 %) | 2.59 / 1.85 / 2.80 / 11.90 | 46.6 % (159.5) | 3.68 (2.3 %): 2.19 / 1.49 |
| auto, chosen leaving one scroll out (rule t0.850 R1) | 0.352 | 2.9 % | 9.5 % (4.3) | 0.06 (1.3 %) | 0.06 / 0.00 / 0.00 / 0.00 | 36.3 % (16.2) | 1.80 (10.0 %) | 1.33 / 0.21 / 0.00 / 0.25 | 29.8 % (102.2) | 0.61 (0.6 %): 0.41 / 0.20 |

## pherc0139-w016 (PHerc0139; 3.8 mm² ink, 12.6 mm² no-ink, 9.596 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.207 | 9.3 % | 26.2 % (1.0) | 0.08 (7.4 %) | 0.06 / 0.01 / 0.00 / 0.00 | 53.4 % (2.0) | 0.51 (20.0 %) | 0.43 / 0.08 / 0.00 / 0.00 | 13.3 % (1.7) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-2 presses | 0.258 | 1.1 % | 34.5 % (1.3) | 0.10 (7.2 %) | 0.08 / 0.02 / 0.00 / 0.00 | 57.4 % (2.2) | 0.57 (20.8 %) | 0.49 / 0.08 / 0.00 / 0.00 | 22.7 % (2.9) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-4 presses | 0.244 | 0.0 % | 38.0 % (1.4) | 0.14 (8.7 %) | 0.11 / 0.03 / 0.00 / 0.00 | 67.6 % (2.6) | 0.74 (22.4 %) | 0.57 / 0.16 / 0.00 / 0.00 | 32.0 % (4.0) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-8 presses | 0.000 | 96.1 % | 38.7 % (1.5) | 0.40 (21.5 %) | 0.13 / 0.03 / 0.00 / 0.24 | 66.8 % (2.5) | 1.13 (30.7 %) | 0.56 / 0.18 / 0.02 / 0.36 | 33.4 % (4.2) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-16 presses (viewer default) | 0.000 | 100.0 % | 38.5 % (1.5) | 1.19 (44.8 %) | 0.16 / 0.25 / 0.26 / 0.52 | 67.0 % (2.5) | 3.14 (55.2 %) | 0.71 / 0.53 / 0.74 / 1.16 | 20.9 % (2.6) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto, chosen leaving one scroll out (rule t0.850 R1) | 0.306 | 16.8 % | 23.2 % (0.9) | 0.04 (4.0 %) | 0.03 / 0.00 / 0.00 / 0.00 | 48.7 % (1.8) | 0.37 (16.6 %) | 0.33 / 0.04 / 0.00 / 0.00 | 22.7 % (2.9) | 0.00 (0.0 %): 0.00 / 0.00 |

## pherc0814-46527 (PHerc0814; 5.5 mm² ink, 9.3 mm² no-ink, 9.596 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.239 | 0.0 % | 34.6 % (1.9) | 0.20 (9.6 %) | 0.11 / 0.09 / 0.01 / 0.00 | 49.2 % (2.7) | 0.67 (19.8 %) | 0.23 / 0.26 / 0.17 / 0.00 | 13.2 % (1.2) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-2 presses | 0.148 | 0.1 % | 38.7 % (2.1) | 0.31 (12.6 %) | 0.13 / 0.13 / 0.04 / 0.00 | 51.9 % (2.9) | 0.71 (19.9 %) | 0.25 / 0.28 / 0.18 / 0.00 | 16.6 % (1.5) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-4 presses | 0.187 | 0.1 % | 40.3 % (2.2) | 0.30 (12.0 %) | 0.13 / 0.13 / 0.04 / 0.00 | 53.5 % (3.0) | 0.76 (20.4 %) | 0.28 / 0.31 / 0.17 / 0.00 | 17.7 % (1.6) | 0.01 (0.5 %): 0.00 / 0.01 |
| auto +-8 presses | 0.198 | 0.1 % | 42.9 % (2.4) | 0.31 (11.7 %) | 0.14 / 0.13 / 0.04 / 0.00 | 54.5 % (3.0) | 0.88 (22.6 %) | 0.35 / 0.36 / 0.16 / 0.00 | 27.7 % (2.6) | 0.22 (7.9 %): 0.07 / 0.14 |
| auto +-16 presses (viewer default) | 0.199 | 0.0 % | 43.5 % (2.4) | 0.32 (11.8 %) | 0.14 / 0.14 / 0.04 / 0.00 | 55.7 % (3.1) | 1.01 (24.8 %) | 0.43 / 0.38 / 0.20 / 0.00 | 39.1 % (3.6) | 1.11 (23.5 %): 0.34 / 0.77 |
| auto, chosen leaving one scroll out (rule t0.800 R1) | 0.196 | 0.0 % | 31.4 % (1.7) | 0.16 (8.5 %) | 0.08 / 0.08 / 0.00 / 0.00 | 47.0 % (2.6) | 0.50 (16.3 %) | 0.19 / 0.21 / 0.11 / 0.00 | 16.6 % (1.5) | 0.00 (0.0 %): 0.00 / 0.00 |

## pherc1667-w029 (PHerc1667; 8.1 mm² ink, 27.1 mm² no-ink, 9.596 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.176 | – | 21.0 % (1.7) | 0.16 (8.8 %) | 0.12 / 0.04 / 0.00 / 0.00 | 46.9 % (3.8) | 1.36 (26.3 %) | 0.55 / 0.48 / 0.14 / 0.18 | 21.4 % (5.8) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-2 presses | 0.152 | – | 24.2 % (2.0) | 0.25 (11.3 %) | 0.18 / 0.07 / 0.00 / 0.00 | 54.1 % (4.4) | 1.42 (24.5 %) | 0.55 / 0.51 / 0.15 / 0.21 | 26.4 % (7.2) | 0.08 (1.1 %): 0.06 / 0.02 |
| auto +-4 presses | 0.179 | – | 29.4 % (2.4) | 0.26 (10.0 %) | 0.19 / 0.07 / 0.00 / 0.00 | 61.9 % (5.0) | 1.61 (24.3 %) | 0.58 / 0.55 / 0.19 / 0.28 | 31.1 % (8.4) | 0.07 (0.8 %): 0.06 / 0.01 |
| auto +-8 presses | 0.137 | – | 37.3 % (3.0) | 0.71 (19.0 %) | 0.22 / 0.08 / 0.00 / 0.41 | 65.3 % (5.3) | 2.65 (33.3 %) | 0.66 / 0.55 / 0.26 / 1.18 | 43.0 % (11.7) | 0.15 (1.3 %): 0.10 / 0.05 |
| auto +-16 presses (viewer default) | 0.093 | – | 40.3 % (3.3) | 0.93 (22.2 %) | 0.28 / 0.18 / 0.05 / 0.42 | 66.8 % (5.4) | 3.74 (40.9 %) | 0.81 / 0.83 / 0.54 / 1.55 | 42.4 % (11.5) | 0.15 (1.3 %): 0.10 / 0.05 |
| auto, chosen leaving one scroll out (rule t0.850 R1) | 0.155 | 0.0 % | 15.6 % (1.3) | 0.12 (9.0 %) | 0.10 / 0.02 / 0.00 / 0.00 | 37.8 % (3.1) | 0.98 (24.3 %) | 0.47 / 0.37 / 0.09 / 0.06 | 26.4 % (7.2) | 0.08 (1.2 %): 0.06 / 0.03 |

## pherc0139-w016-c936 (PHerc0139; 3.8 mm² ink, 12.6 mm² no-ink, 9.362 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.276 | – | 21.8 % (0.8) | 0.02 (2.1 %) | 0.02 / 0.00 / 0.00 / 0.00 | 55.4 % (2.1) | 0.55 (20.6 %) | 0.45 / 0.10 / 0.00 / 0.00 | 16.5 % (2.1) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-2 presses | 0.224 | – | 28.9 % (1.1) | 0.09 (7.6 %) | 0.08 / 0.01 / 0.00 / 0.00 | 55.7 % (2.1) | 0.52 (19.7 %) | 0.42 / 0.10 / 0.00 / 0.00 | 25.4 % (3.2) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-4 presses | 0.282 | – | 34.1 % (1.3) | 0.10 (6.9 %) | 0.08 / 0.01 / 0.00 / 0.00 | 60.0 % (2.3) | 0.56 (19.7 %) | 0.44 / 0.12 / 0.00 / 0.00 | 31.5 % (4.0) | 0.07 (1.7 %): 0.06 / 0.01 |
| auto +-8 presses | 0.285 | – | 34.3 % (1.3) | 0.10 (7.0 %) | 0.08 / 0.01 / 0.00 / 0.00 | 59.1 % (2.2) | 0.56 (19.9 %) | 0.43 / 0.12 / 0.00 / 0.01 | 47.2 % (5.9) | 0.10 (1.6 %): 0.09 / 0.01 |
| auto +-16 presses (viewer default) | 0.013 | – | 34.6 % (1.3) | 0.71 (34.9 %) | 0.09 / 0.07 / 0.08 / 0.46 | 60.7 % (2.3) | 2.34 (50.4 %) | 0.54 / 0.35 / 0.37 / 1.08 | 17.1 % (2.2) | 0.00 (0.1 %): 0.00 / 0.00 |
| auto, chosen leaving one scroll out (rule t0.850 R1) | 0.189 | 7.0 % | 5.3 % (0.2) | 0.00 (0.0 %) | 0.00 / 0.00 / 0.00 / 0.00 | 31.8 % (1.2) | 0.18 (12.7 %) | 0.17 / 0.00 / 0.00 / 0.00 | 25.4 % (3.2) | 0.00 (0.0 %): 0.00 / 0.00 |

## pherc0814-46527-c936 (PHerc0814; 5.3 mm² ink, 8.8 mm² no-ink, 9.362 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.311 | 0.0 % | 22.3 % (1.2) | 0.00 (0.0 %) | 0.00 / 0.00 / 0.00 / 0.00 | 38.0 % (2.0) | 0.20 (9.0 %) | 0.10 / 0.07 / 0.03 / 0.00 | 6.0 % (0.5) | 0.00 (0.0 %): 0.00 / 0.00 |
| auto +-2 presses | 0.323 | – | 24.6 % (1.3) | 0.00 (0.0 %) | 0.00 / 0.00 / 0.00 / 0.00 | 38.5 % (2.0) | 0.23 (10.1 %) | 0.13 / 0.08 / 0.02 / 0.00 | 8.8 % (0.8) | 0.12 (13.4 %): 0.07 / 0.05 |
| auto +-4 presses | 0.280 | 0.0 % | 27.8 % (1.5) | 0.04 (2.8 %) | 0.04 / 0.00 / 0.00 / 0.00 | 47.3 % (2.5) | 0.50 (16.7 %) | 0.27 / 0.20 / 0.04 / 0.00 | 16.1 % (1.4) | 0.16 (10.2 %): 0.09 / 0.07 |
| auto +-8 presses | 0.291 | 0.0 % | 31.8 % (1.7) | 0.06 (3.4 %) | 0.06 / 0.00 / 0.00 / 0.00 | 49.8 % (2.6) | 0.76 (22.3 %) | 0.37 / 0.26 / 0.12 / 0.01 | 18.5 % (1.6) | 0.29 (15.2 %): 0.16 / 0.13 |
| auto +-16 presses (viewer default) | 0.291 | 0.0 % | 31.7 % (1.7) | 0.06 (3.4 %) | 0.06 / 0.00 / 0.00 / 0.00 | 49.8 % (2.6) | 0.77 (22.6 %) | 0.37 / 0.28 / 0.12 / 0.01 | 33.1 % (2.9) | 0.71 (19.7 %): 0.45 / 0.26 |
| auto, chosen leaving one scroll out (rule t0.800 R1) | 0.344 | 0.4 % | 18.1 % (1.0) | 0.00 (0.0 %) | 0.00 / 0.00 / 0.00 / 0.00 | 32.6 % (1.7) | 0.02 (1.0 %) | 0.02 / 0.00 / 0.00 / 0.00 | 8.8 % (0.8) | 0.12 (13.4 %): 0.07 / 0.05 |

## w02_fine (Paris 4 w02; 100.1 mm² ink, 327.7 mm² no-ink, 9.596 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.583 | 10.4 % | 46.9 % (46.9) | 0.56 (1.2 %) | 0.28 / 0.04 / 0.04 / 0.20 | 79.3 % (79.3) | 8.59 (9.8 %) | 5.64 / 0.86 / 0.41 / 1.67 | 37.3 % (122.3) | 0.04 (0.0 %): 0.03 / 0.00 |
| auto +-2 presses | 0.519 | 11.5 % | 50.5 % (50.6) | 1.37 (2.6 %) | 0.42 / 0.07 / 0.08 / 0.80 | 80.7 % (80.8) | 9.37 (10.4 %) | 5.75 / 0.95 / 0.39 / 2.29 | 44.7 % (146.4) | 0.07 (0.0 %): 0.06 / 0.01 |
| auto +-4 presses | 0.482 | 14.7 % | 53.3 % (53.3) | 2.02 (3.6 %) | 0.63 / 0.13 / 0.13 / 1.13 | 81.5 % (81.6) | 12.36 (13.2 %) | 6.27 / 1.44 / 0.79 / 3.87 | 47.6 % (155.9) | 0.09 (0.1 %): 0.06 / 0.03 |
| auto +-8 presses | 0.227 | 19.2 % | 57.5 % (57.6) | 7.67 (11.8 %) | 1.24 / 0.71 / 0.95 / 4.77 | 83.3 % (83.3) | 26.00 (23.8 %) | 8.37 / 3.12 / 2.40 / 12.13 | 48.0 % (157.3) | 0.39 (0.2 %): 0.19 / 0.20 |
| auto +-16 presses (viewer default) | 0.086 | 32.5 % | 61.9 % (61.9) | 23.64 (27.6 %) | 3.42 / 3.05 / 4.34 / 12.83 | 85.1 % (85.2) | 55.89 (39.6 %) | 11.47 / 8.52 / 9.14 / 26.76 | 40.2 % (131.7) | 1.52 (1.1 %): 0.62 / 0.90 |
| auto, chosen leaving one scroll out (rule t0.800 R2) | 0.613 | 15.9 % | 36.4 % (36.4) | 0.05 (0.1 %) | 0.05 / 0.00 / 0.00 / 0.00 | 69.2 % (69.3) | 3.37 (4.6 %) | 3.14 / 0.23 / 0.00 / 0.00 | 49.3 % (161.6) | 0.09 (0.1 %): 0.06 / 0.03 |

## w02_dls (Paris 4 w02; 83.7 mm² ink, 266.1 mm² no-ink, 7.91 µm)

| reading | ink found at FPR 0.5 % | decoy cut: true FDR @1 % | green: ink found (mm²) | green: wrong mm² (share of marks) | green wrong by distance to ink, mm²: ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 mm | orange: ink found (mm²) | orange: wrong mm² (share) | orange wrong by distance, mm² | red: no-ink found (mm²) | red: wrong mm² (share): stroke edge / inside |
|---|---|---|---|---|---|---|---|---|---|---|
| depth 0 | 0.436 | 4.9 % | 23.3 % (19.5) | 0.08 (0.4 %) | 0.08 / 0.00 / 0.00 / 0.00 | 54.8 % (45.9) | 3.78 (7.6 %) | 2.35 / 0.45 / 0.15 / 0.83 | 10.6 % (28.3) | 0.38 (1.3 %): 0.33 / 0.04 |
| auto +-2 presses | 0.436 | 4.4 % | 26.4 % (22.1) | 0.19 (0.8 %) | 0.14 / 0.04 / 0.00 / 0.00 | 57.3 % (48.0) | 4.23 (8.1 %) | 2.53 / 0.67 / 0.28 / 0.75 | 16.4 % (43.7) | 0.55 (1.3 %): 0.47 / 0.08 |
| auto +-4 presses | 0.433 | 3.3 % | 28.3 % (23.7) | 0.24 (1.0 %) | 0.19 / 0.05 / 0.00 / 0.00 | 59.2 % (49.5) | 4.83 (8.9 %) | 2.75 / 0.77 / 0.32 / 0.99 | 21.8 % (57.9) | 0.91 (1.5 %): 0.72 / 0.19 |
| auto +-8 presses | 0.318 | 8.4 % | 30.3 % (25.4) | 1.06 (4.0 %) | 0.33 / 0.18 / 0.06 / 0.49 | 60.9 % (51.0) | 9.76 (16.1 %) | 3.65 / 1.66 / 1.06 / 3.40 | 28.0 % (74.4) | 1.78 (2.3 %): 1.25 / 0.53 |
| auto +-16 presses (viewer default) | 0.069 | 22.1 % | 31.8 % (26.6) | 6.33 (19.2 %) | 0.72 / 0.89 / 1.17 / 3.55 | 62.5 % (52.3) | 24.40 (31.8 %) | 4.88 / 3.49 / 3.76 / 12.26 | 31.5 % (83.8) | 4.44 (5.0 %): 3.11 / 1.33 |
| auto, chosen leaving one scroll out (rule t0.800 R2) | 0.387 | 6.5 % | 14.0 % (11.7) | 0.02 (0.2 %) | 0.02 / 0.00 / 0.00 / 0.00 | 39.6 % (33.2) | 1.45 (4.2 %) | 1.00 / 0.21 / 0.10 / 0.13 | 21.8 % (58.0) | 0.91 (1.5 %): 0.72 / 0.19 |
