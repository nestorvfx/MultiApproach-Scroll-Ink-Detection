# D1 evaluation (2026-11-12T22:51:52Z)

Eight held-out sentinel items, forward reading, ink found at FPR 0.5 % (mean ± paired SE). Recorded A-D numbers on the same items and pixels (tta20): A production 0.323 / mean of 20 0.349, B production 0.284 / mean of 20 0.294, C production 0.362 / mean of 20 0.348, D production 0.380 / mean of 20 0.355

## Models (D's reading: plain, depth ×1.25 / in-plane ×0.8, 180°)

| Model | Kind | Ink found | vs pick | AUC / AP | False ink by strokes |
|---|---|---|---|---|---|
| d1_05k | checkpoint | 0.294 ± 0.030 | -0.056 ± 0.022 | 0.900 / 0.778 | 0.16 % |
| d1_10k | checkpoint | 0.257 ± 0.030 | -0.093 ± 0.028 | 0.894 / 0.758 | 0.20 % |
| d1_15k | checkpoint | 0.301 ± 0.036 | -0.049 ± 0.028 | 0.896 / 0.783 | 0.21 % |
| d1_20k | checkpoint | 0.340 ± 0.028 | -0.010 ± 0.011 | 0.890 / 0.783 | 0.18 % |
| d1_25k | checkpoint | 0.338 ± 0.029 | -0.011 ± 0.010 | 0.887 / 0.781 | 0.16 % |
| d1_avg_10k-25k | average | 0.339 ± 0.029 | -0.011 ± 0.013 | 0.913 / 0.809 | 0.18 % |
| d1_avg_15k-25k | average | 0.349 ± 0.029 | -0.001 ± 0.008 | 0.906 / 0.803 | 0.18 % |
| **d1_avg_20k-25k** | average | 0.350 ± 0.030 | – | 0.901 / 0.801 | 0.16 % |
| d1_greedy_5k-20k-25k | greedy average | 0.312 ± 0.030 | -0.038 ± 0.021 | 0.914 / 0.804 | 0.16 % |
| d1_ft5 | fine-tune (reported only) | 0.315 ± 0.029 | -0.035 ± 0.017 | 0.908 / 0.785 | 0.12 % |
| ensemble d1_20k + d1_25k | prediction ensemble (reported only) | 0.354 ± 0.029 | +0.004 ± 0.007 | 0.902 / 0.799 | 0.15 % |

## Readings of d1_avg_20k-25k

Pick (rule 2): **greedy** = transpose + rot180; best by mean greedy; tied within 1 SE: greedy.

| Reading | Views | Ink found | AUC / AP | False ink by strokes |
|---|---|---|---|---|
| transpose + rot180 + dz-2 + flipy | 4 | 0.383 ± 0.028 | 0.911 / 0.810 | 0.15 % |
| xy1.3 + rot180 + rot270 + xy1.15 | 4 | 0.381 ± 0.031 | 0.917 / 0.823 | 0.20 % |
| transpose + rot180 | 2 | 0.380 ± 0.026 | 0.903 / 0.802 | 0.14 % |
| rot180 + transpose | 2 | 0.380 ± 0.026 | 0.903 / 0.802 | 0.14 % |
| xy1.3 + xy1.15 + rs1.25_0.8 + transpose + dz-2 + dz-1 + gamma0.8 | 7 | 0.375 ± 0.030 | 0.915 / 0.816 | 0.21 % |
| base + rot90 + rot180 + rot270 + flipx + flipy + transpose + transverse + xy0.8 + xy0.9 + xy1.15 + xy1.3 + rs1.25_0.8 + rs0.85_1 + rs1.15_1 + dz-2 + dz-1 + dz1 + dz2 + blur0.8 | 20 | 0.361 ± 0.030 | 0.914 / 0.810 | 0.21 % |
| base + rot90 + rot180 + rot270 + flipx + flipy + transpose + transverse | 8 | 0.357 ± 0.029 | 0.911 / 0.804 | 0.20 % |
| base + rot90 + rot180 + rot270 | 4 | 0.353 ± 0.029 | 0.908 / 0.803 | 0.22 % |
| base + rot90 + rot180 + rot270 + flipx + flipy + transpose + transverse + xy0.8 + xy0.9 + xy1.15 + xy1.3 + rs1.25_0.8 + rs0.85_1 + rs1.15_1 + dz-2 + dz-1 + dz1 + dz2 + blur0.8 + xy0.7 + rs0.8_0.8 + rs0.9_0.9 + rs1.12_1.12 + rs1.25_1.25 + rs0.8_1 + rs1.25_1 + gamma0.8 + gamma1.25 + blur1.2 + zblur0.8 + sharp0.5 + shx-12 + shx12 + shy-12 + shy12 | 36 | 0.351 ± 0.030 | 0.913 / 0.803 | 0.18 % |
| base + rs1.25_0.8 + rot180 | 3 | 0.350 ± 0.030 | 0.901 / 0.801 | 0.16 % |
| transpose | 1 | 0.344 ± 0.029 | 0.893 / 0.783 | 0.21 % |
| base + xy0.7 + xy0.8 + xy0.9 + xy1.15 + xy1.3 | 6 | 0.344 ± 0.030 | 0.907 / 0.800 | 0.14 % |
| rot180 + flipy | 2 | 0.344 ± 0.029 | 0.898 / 0.792 | 0.25 % |
| base + xy0.7 + rs1.25_0.8 + rot180 | 4 | 0.344 ± 0.030 | 0.895 / 0.792 | 0.11 % |
| flipy | 1 | 0.341 ± 0.030 | 0.892 / 0.781 | 0.26 % |
| base + rot180 | 2 | 0.341 ± 0.029 | 0.899 / 0.796 | 0.17 % |
| xy1.3 | 1 | 0.340 ± 0.030 | 0.905 / 0.806 | 0.21 % |
| flipx | 1 | 0.336 ± 0.029 | 0.879 / 0.763 | 0.20 % |
| rs1.12_1.12 | 1 | 0.336 ± 0.029 | 0.911 / 0.810 | 0.15 % |
| xy1.15 | 1 | 0.331 ± 0.034 | 0.908 / 0.807 | 0.17 % |
| gamma0.8 | 1 | 0.327 ± 0.031 | 0.893 / 0.781 | 0.22 % |
| base | 1 | 0.321 ± 0.030 | 0.890 / 0.773 | 0.21 % |
| rs0.9_0.9 | 1 | 0.321 ± 0.029 | 0.882 / 0.764 | 0.12 % |
| rot180 | 1 | 0.319 ± 0.027 | 0.885 / 0.772 | 0.29 % |
| base + dz-2 + dz-1 + dz1 + dz2 | 5 | 0.307 ± 0.032 | 0.903 / 0.795 | 0.21 % |

Screen, every single view (point estimate): transpose 0.344, flipy 0.341, xy1.3 0.340, flipx 0.336, rs1.12_1.12 0.335, xy1.15 0.331, gamma0.8 0.327, rot90 0.323, shx-12 0.323, base 0.321, rs0.9_0.9 0.321, xy0.9 0.320, rot180 0.319, rs1.15_1 0.318, rs0.85_1 0.317, shy12 0.309, rs1.25_1.25 0.309, sharp0.5 0.308, rs1.25_1 0.308, gamma1.25 0.307, blur0.8 0.306, shx12 0.306, zblur0.8 0.306, dz1 0.300, rs0.8_1 0.296, xy0.8 0.296, rs1.25_0.8 0.296, dz-2 0.296, rot270 0.294, shy-12 0.293, blur1.2 0.290, transverse 0.288, xy0.7 0.288, rs0.8_0.8 0.284, dz-1 0.266, dz2 0.248

Leaving each scroll out (the whole selection on the other scrolls, scored on the held-out one), item mean: selected 0.300, D's reading 0.350, mean of the 20 0.361, base 0.321

## Automatic labels

D1's own thresholds by C's rule against A's recorded production purity:

- picked: {'green': 0.81, 'orange': 0.655, 'red': None}
- D's reading: {'green': 0.775, 'orange': 0.62, 'red': None}
- mean of tta20's 20: {'green': 0.785, 'orange': 0.625, 'red': 0.245}
- greedy: {'green': 0.81, 'orange': 0.655, 'red': None}

| Reading | Thresholds | Group | Green found / wrong (real) | Red found / wrong |
|---|---|---|---|---|
| picked | D thresholds | six ESRF items | 19.1 % / 6.14 % (2.98 %) | 26.7 % / 1.02 % |
| picked | D thresholds | Paris 4 w02 | 48.5 % / 1.06 % (0.34 %) | 29.2 % / 0.00 % |
| picked | D thresholds | all 8 items | 40.3 % / 1.76 % (0.71 %) | 28.2 % / 0.40 % |
| picked | own thresholds | six ESRF items | 0.6 % / 1.24 % (1.24 %) | 26.7 % / 1.02 % |
| picked | own thresholds | Paris 4 w02 | 0.8 % / 0.00 % (0.00 %) | 29.2 % / 0.00 % |
| picked | own thresholds | all 8 items | 0.8 % / 0.27 % (0.27 %) | 28.2 % / 0.40 % |
| D's reading | D thresholds | six ESRF items | 17.7 % / 4.63 % (1.64 %) | 28.4 % / 0.99 % |
| D's reading | D thresholds | Paris 4 w02 | 45.3 % / 0.80 % (0.23 %) | 27.4 % / 0.00 % |
| D's reading | D thresholds | all 8 items | 37.6 % / 1.32 % (0.42 %) | 27.8 % / 0.42 % |
| D's reading | own thresholds | six ESRF items | 11.6 % / 3.24 % (1.26 %) | 28.4 % / 0.99 % |
| D's reading | own thresholds | Paris 4 w02 | 32.1 % / 0.20 % (0.01 %) | 27.4 % / 0.00 % |
| D's reading | own thresholds | all 8 items | 26.3 % / 0.58 % (0.17 %) | 27.8 % / 0.42 % |
| mean of tta20's 20 | D thresholds | six ESRF items | 17.1 % / 4.58 % (1.78 %) | 26.1 % / 0.65 % |
| mean of tta20's 20 | D thresholds | Paris 4 w02 | 45.7 % / 0.74 % (0.23 %) | 27.8 % / 0.00 % |
| mean of tta20's 20 | D thresholds | all 8 items | 37.7 % / 1.24 % (0.43 %) | 27.1 % / 0.26 % |
| mean of tta20's 20 | own thresholds | six ESRF items | 8.0 % / 2.30 % (1.17 %) | 8.0 % / 0.25 % |
| mean of tta20's 20 | own thresholds | Paris 4 w02 | 21.6 % / 0.10 % (0.00 %) | 15.9 % / 0.00 % |
| mean of tta20's 20 | own thresholds | all 8 items | 17.8 % / 0.39 % (0.15 %) | 12.7 % / 0.07 % |
| greedy | D thresholds | six ESRF items | 19.1 % / 6.14 % (2.98 %) | 26.7 % / 1.02 % |
| greedy | D thresholds | Paris 4 w02 | 48.5 % / 1.06 % (0.34 %) | 29.2 % / 0.00 % |
| greedy | D thresholds | all 8 items | 40.3 % / 1.76 % (0.71 %) | 28.2 % / 0.40 % |
| greedy | own thresholds | six ESRF items | 0.6 % / 1.24 % (1.24 %) | 26.7 % / 1.02 % |
| greedy | own thresholds | Paris 4 w02 | 0.8 % / 0.00 % (0.00 %) | 29.2 % / 0.00 % |
| greedy | own thresholds | all 8 items | 0.8 % / 0.27 % (0.27 %) | 28.2 % / 0.40 % |

Label-view search (most green at A's recorded purity): xy1.3 22.0 % at 0.775; xy1.3+xy0.7 34.3 % at 0.745; xy1.3+xy0.7+rs0.85_1 37.5 % at 0.74; xy1.3+xy0.7+rs0.85_1+flipy 38.3 % at 0.74
