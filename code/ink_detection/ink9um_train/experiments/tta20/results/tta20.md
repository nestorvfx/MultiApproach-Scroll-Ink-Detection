## A

Production views: base, rot180; thresholds green ≥ 0.75, orange ≥ 0.6, red ≤ 0.28.

| Reading | Ink found at FPR 0.5 % | − production (paired) | AUC | AP | False ink by strokes |
|---|---|---|---|---|---|
| **mean of the 20** | 0.349 ± 0.029 | +0.026 ± 0.011 | 0.910 | 0.811 | 0.17 % |
| **production reading** | 0.323 ± 0.030 | +0.000 ± 0.000 | 0.906 | 0.801 | 0.17 % |
| rot 90 | 0.318 ± 0.030 | -0.004 ± 0.020 | 0.892 | 0.780 | 0.24 % |
| blur 0.8 px | 0.316 ± 0.027 | -0.006 ± 0.014 | 0.884 | 0.777 | 0.20 % |
| window +1 layer | 0.308 ± 0.031 | -0.015 ± 0.019 | 0.892 | 0.787 | 0.25 % |
| in-plane x1.15 | 0.306 ± 0.030 | -0.017 ± 0.022 | 0.890 | 0.784 | 0.28 % |
| as rendered | 0.305 ± 0.030 | -0.017 ± 0.012 | 0.893 | 0.786 | 0.24 % |
| in-plane x0.9 | 0.304 ± 0.029 | -0.018 ± 0.020 | 0.888 | 0.776 | 0.22 % |
| window +2 layers | 0.304 ± 0.030 | -0.019 ± 0.022 | 0.888 | 0.779 | 0.27 % |
| depth x1.15 | 0.304 ± 0.030 | -0.019 ± 0.015 | 0.889 | 0.781 | 0.25 % |
| rot 180 | 0.299 ± 0.029 | -0.023 ± 0.012 | 0.892 | 0.777 | 0.19 % |
| rot 270 | 0.291 ± 0.029 | -0.032 ± 0.021 | 0.902 | 0.781 | 0.18 % |
| in-plane x1.3 | 0.290 ± 0.024 | -0.033 ± 0.021 | 0.873 | 0.760 | 0.29 % |
| transpose | 0.276 ± 0.025 | -0.046 ± 0.022 | 0.883 | 0.759 | 0.15 % |
| mirror x | 0.276 ± 0.026 | -0.047 ± 0.017 | 0.875 | 0.749 | 0.26 % |
| window -1 layer | 0.267 ± 0.030 | -0.056 ± 0.019 | 0.891 | 0.772 | 0.29 % |
| in-plane x0.8 | 0.267 ± 0.027 | -0.056 ± 0.022 | 0.861 | 0.729 | 0.22 % |
| anti-transpose | 0.266 ± 0.028 | -0.056 ± 0.021 | 0.875 | 0.738 | 0.26 % |
| depth x0.85 | 0.265 ± 0.029 | -0.058 ± 0.021 | 0.883 | 0.765 | 0.22 % |
| depth x1.25, in-plane x0.8 | 0.260 ± 0.027 | -0.063 ± 0.022 | 0.844 | 0.707 | 0.25 % |
| mirror y | 0.254 ± 0.028 | -0.069 ± 0.025 | 0.895 | 0.774 | 0.31 % |
| window -2 layers | 0.245 ± 0.031 | -0.077 ± 0.019 | 0.885 | 0.755 | 0.31 % |

Automatic labels at the approach's own thresholds, all 8 items (areas pooled in mm²; *beyond* = wrong ink more than 0.1 mm from labelled ink; F*k* = green where at least *k* of the 20 views are green, red where at least *k* are red and none green):

| Reading | Green found | Green wrong (beyond 0.1 mm) | Green wrong mm² by distance ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 | Orange found / wrong | Red found | Red wrong (edge / inside mm²) |
|---|---|---|---|---|---|---|
| **production reading** | 30.7 % (79.5 mm²) | 1.44 % (0.52 %) | 0.73 / 0.17 / 0.06 / 0.19 | 61.9 % / 10.6 % | 23.2 % (233.7 mm²) | 0.245 % (0.48 / 0.09) |
| **mean of the 20** | 27.1 % (69.3 mm²) | 0.53 % (0.06 %) | 0.33 / 0.04 / 0.00 / 0.00 | 60.3 % / 9.0 % | 23.5 % (237.2 mm²) | 0.074 % (0.14 / 0.03) |
| F1 | 48.1 % (131.7 mm²) | 6.76 % (3.08 %) | 4.85 / 1.78 / 0.68 / 1.60 | – | 49.2 % (502.7 mm²) | 1.524 % (4.20 / 3.47) |
| F5 | 36.4 % (94.9 mm²) | 2.27 % (0.76 %) | 1.44 / 0.33 / 0.09 / 0.30 | – | 29.1 % (294.2 mm²) | 0.313 % (0.56 / 0.36) |
| F10 | 30.3 % (78.3 mm²) | 1.21 % (0.37 %) | 0.66 / 0.15 / 0.02 / 0.12 | – | 18.9 % (190.9 mm²) | 0.134 % (0.20 / 0.06) |
| F15 | 24.3 % (62.2 mm²) | 0.46 % (0.04 %) | 0.27 / 0.02 / 0.00 / 0.00 | – | 10.8 % (108.4 mm²) | 0.014 % (0.01 / 0.00) |
| F20 | 13.9 % (35.3 mm²) | 0.02 % (0.00 %) | 0.01 / 0.00 / 0.00 / 0.00 | – | 2.4 % (23.9 mm²) | 0.000 % (0.00 / 0.00) |

Per group, green / red found and wrong:

| Reading | Group | Green found / wrong (beyond) | Red found / wrong |
|---|---|---|---|
| **production reading** | six ESRF items | 16.6 % / 4.41 % (1.27 %) | 20.3 % / 0.309 % |
| **production reading** | Paris 4 w02 | 36.2 % / 0.89 % (0.38 %) | 25.2 % / 0.209 % |
| **mean of the 20** | six ESRF items | 13.1 % / 2.23 % (0.40 %) | 20.4 % / 0.185 % |
| **mean of the 20** | Paris 4 w02 | 32.4 % / 0.26 % (0.00 %) | 25.7 % / 0.013 % |
| F10 | six ESRF items | 17.2 % / 4.25 % (1.28 %) | 14.9 % / 0.348 % |
| F10 | Paris 4 w02 | 35.4 % / 0.61 % (0.19 %) | 21.7 % / 0.032 % |
| F15 | six ESRF items | 11.4 % / 2.36 % (0.28 %) | 7.1 % / 0.051 % |
| F15 | Paris 4 w02 | 29.2 % / 0.17 % (0.00 %) | 13.3 % / 0.000 % |

The mean of the 20 at its own thresholds (C's rule: green / orange real errors per group no larger a share than the production reading's at its thresholds; red at least as pure on every item); pixels pooled:

| Chosen on | Thresholds g / o / r | Evaluated on | Mean20 green found / wrong / real | Production green | Mean20 red found / wrong | Production red |
|---|---|---|---|---|---|---|
| all items | 0.715 / 0.575 / 0.28 | all 8 items | 37.2 % / 1.89 % / 0.45 % | 29.7 % / 1.32 % / 0.46 % | 22.1 % / 0.073 % | 21.7 % / 0.286 % |
| the other scrolls | 0.72 / 0.56 / 0.28 | Fragment 6 | 16.8 % / 2.93 % / 0.27 % | 11.8 % / 1.74 % / 0.05 % | 21.3 % / 0.213 % | 21.3 % / 0.354 % |
| the other scrolls | 0.715 / 0.575 / 0.28 | PHerc0139 | 21.4 % / 4.64 % / 0.37 % | 24.3 % / 5.40 % / 0.77 % | 13.7 % / 0.000 % | 12.3 % / 0.000 % |
| the other scrolls | 0.715 / 0.575 / 0.29 | PHerc0814 | 33.0 % / 6.42 % / 3.78 % | 28.7 % / 5.65 % / 3.03 % | 12.8 % / 2.203 % | 10.4 % / 0.000 % |
| the other scrolls | 0.725 / 0.585 / 0.28 | PHerc1667 | 20.2 % / 5.60 % / 0.41 % | 19.5 % / 8.91 % / 2.13 % | 21.4 % / 0.000 % | 21.3 % / 0.000 % |
| the other scrolls | 0.715 / 0.575 / 0.28 | Paris 4 w02 | 42.3 % / 1.44 % / 0.32 % | 33.9 % / 0.82 % / 0.33 % | 23.0 % / 0.016 % | 22.5 % / 0.274 % |

## B

Production views: base, rot180; thresholds green ≥ 0.743, orange ≥ 0.6, red ≤ 0.307.

| Reading | Ink found at FPR 0.5 % | − production (paired) | AUC | AP | False ink by strokes |
|---|---|---|---|---|---|
| **mean of the 20** | 0.294 ± 0.030 | +0.010 ± 0.009 | 0.892 | 0.780 | 0.15 % |
| **production reading** | 0.284 ± 0.030 | +0.000 ± 0.000 | 0.892 | 0.775 | 0.21 % |
| transpose | 0.275 ± 0.029 | -0.009 ± 0.017 | 0.866 | 0.741 | 0.25 % |
| rot 180 | 0.274 ± 0.026 | -0.010 ± 0.014 | 0.875 | 0.745 | 0.19 % |
| mirror y | 0.273 ± 0.029 | -0.011 ± 0.011 | 0.875 | 0.750 | 0.24 % |
| window +2 layers | 0.273 ± 0.028 | -0.011 ± 0.017 | 0.878 | 0.756 | 0.19 % |
| in-plane x1.15 | 0.269 ± 0.027 | -0.015 ± 0.018 | 0.868 | 0.751 | 0.18 % |
| rot 270 | 0.268 ± 0.026 | -0.016 ± 0.016 | 0.858 | 0.731 | 0.20 % |
| anti-transpose | 0.268 ± 0.029 | -0.017 ± 0.016 | 0.874 | 0.748 | 0.22 % |
| in-plane x0.9 | 0.266 ± 0.031 | -0.018 ± 0.016 | 0.880 | 0.756 | 0.23 % |
| depth x0.85 | 0.260 ± 0.029 | -0.024 ± 0.018 | 0.868 | 0.747 | 0.21 % |
| in-plane x0.8 | 0.256 ± 0.028 | -0.028 ± 0.019 | 0.861 | 0.729 | 0.19 % |
| depth x1.15 | 0.246 ± 0.030 | -0.038 ± 0.015 | 0.886 | 0.761 | 0.27 % |
| window -1 layer | 0.246 ± 0.031 | -0.039 ± 0.014 | 0.884 | 0.765 | 0.22 % |
| window +1 layer | 0.245 ± 0.030 | -0.040 ± 0.014 | 0.881 | 0.755 | 0.24 % |
| blur 0.8 px | 0.244 ± 0.028 | -0.040 ± 0.014 | 0.876 | 0.748 | 0.25 % |
| depth x1.25, in-plane x0.8 | 0.243 ± 0.028 | -0.041 ± 0.023 | 0.857 | 0.706 | 0.18 % |
| rot 90 | 0.243 ± 0.028 | -0.042 ± 0.018 | 0.874 | 0.743 | 0.25 % |
| mirror x | 0.237 ± 0.029 | -0.047 ± 0.016 | 0.884 | 0.765 | 0.21 % |
| window -2 layers | 0.236 ± 0.030 | -0.048 ± 0.016 | 0.876 | 0.751 | 0.22 % |
| as rendered | 0.229 ± 0.031 | -0.055 ± 0.014 | 0.888 | 0.763 | 0.33 % |
| in-plane x1.3 | 0.215 ± 0.024 | -0.069 ± 0.021 | 0.839 | 0.697 | 0.30 % |

Automatic labels at the approach's own thresholds, all 8 items (areas pooled in mm²; *beyond* = wrong ink more than 0.1 mm from labelled ink; F*k* = green where at least *k* of the 20 views are green, red where at least *k* are red and none green):

| Reading | Green found | Green wrong (beyond 0.1 mm) | Green wrong mm² by distance ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 | Orange found / wrong | Red found | Red wrong (edge / inside mm²) |
|---|---|---|---|---|---|---|
| **production reading** | 17.0 % (43.7 mm²) | 0.61 % (0.27 %) | 0.15 / 0.03 / 0.00 / 0.09 | 51.2 % / 9.0 % | 16.2 % (163.8 mm²) | 0.156 % (0.20 / 0.05) |
| **mean of the 20** | 14.4 % (36.7 mm²) | 0.20 % (0.00 %) | 0.07 / 0.00 / 0.00 / 0.00 | 48.7 % / 7.8 % | 17.8 % (179.4 mm²) | 0.252 % (0.38 / 0.08) |
| F1 | 32.8 % (86.4 mm²) | 3.25 % (1.42 %) | 1.58 / 0.33 / 0.13 / 0.78 | – | 42.7 % (436.0 mm²) | 1.451 % (3.94 / 2.38) |
| F5 | 21.7 % (55.8 mm²) | 1.06 % (0.49 %) | 0.32 / 0.06 / 0.01 / 0.20 | – | 22.4 % (226.1 mm²) | 0.308 % (0.52 / 0.17) |
| F10 | 16.5 % (42.3 mm²) | 0.35 % (0.09 %) | 0.11 / 0.01 / 0.00 / 0.03 | – | 12.6 % (126.4 mm²) | 0.029 % (0.04 / 0.00) |
| F15 | 11.6 % (29.7 mm²) | 0.11 % (0.00 %) | 0.03 / 0.00 / 0.00 / 0.00 | – | 6.0 % (60.8 mm²) | 0.010 % (0.01 / 0.00) |
| F20 | 4.2 % (10.8 mm²) | 0.00 % (0.00 %) | 0.00 / 0.00 / 0.00 / 0.00 | – | 0.7 % (6.6 mm²) | 0.000 % (0.00 / 0.00) |

Per group, green / red found and wrong:

| Reading | Group | Green found / wrong (beyond) | Red found / wrong |
|---|---|---|---|
| **production reading** | six ESRF items | 7.9 % / 1.14 % (0.14 %) | 17.8 % / 0.046 % |
| **production reading** | Paris 4 w02 | 20.6 % / 0.53 % (0.29 %) | 15.1 % / 0.246 % |
| **mean of the 20** | six ESRF items | 6.3 % / 0.45 % (0.00 %) | 20.7 % / 0.206 % |
| **mean of the 20** | Paris 4 w02 | 17.5 % / 0.17 % (0.00 %) | 15.7 % / 0.295 % |
| F10 | six ESRF items | 7.7 % / 0.48 % (0.00 %) | 13.5 % / 0.009 % |
| F10 | Paris 4 w02 | 19.9 % / 0.33 % (0.11 %) | 11.9 % / 0.044 % |
| F15 | six ESRF items | 4.6 % / 0.20 % (0.00 %) | 6.5 % / 0.000 % |
| F15 | Paris 4 w02 | 14.3 % / 0.09 % (0.00 %) | 5.7 % / 0.018 % |

The mean of the 20 at its own thresholds (C's rule: green / orange real errors per group no larger a share than the production reading's at its thresholds; red at least as pure on every item); pixels pooled:

| Chosen on | Thresholds g / o / r | Evaluated on | Mean20 green found / wrong / real | Production green | Mean20 red found / wrong | Production red |
|---|---|---|---|---|---|---|
| all items | 0.715 / 0.585 / 0.295 | all 8 items | 21.9 % / 0.80 % / 0.12 % | 15.3 % / 0.55 % / 0.24 % | 10.6 % / 0.040 % | 14.5 % / 0.199 % |
| the other scrolls | 0.715 / 0.58 / 0.305 | Fragment 6 | 10.6 % / 1.23 % / 0.00 % | 7.1 % / 0.58 % / 0.00 % | 21.6 % / 0.116 % | 18.0 % / 0.024 % |
| the other scrolls | 0.715 / 0.585 / 0.295 | PHerc0139 | 8.7 % / 1.01 % / 0.00 % | 1.5 % / 0.00 % / 0.00 % | 4.5 % / 0.000 % | 8.1 % / 0.000 % |
| the other scrolls | 0.73 / 0.585 / 0.295 | PHerc0814 | 18.0 % / 0.26 % / 0.00 % | 16.5 % / 2.12 % / 0.37 % | 4.6 % / 0.000 % | 10.4 % / 0.000 % |
| the other scrolls | 0.705 / 0.58 / 0.295 | PHerc1667 | 11.2 % / 10.39 % / 1.32 % | 3.6 % / 0.31 % / 0.00 % | 9.5 % / 0.000 % | 10.8 % / 0.531 % |
| the other scrolls | 0.715 / 0.585 / 0.295 | Paris 4 w02 | 25.1 % / 0.61 % / 0.13 % | 17.7 % / 0.48 % / 0.26 % | 9.3 % / 0.063 % | 13.2 % / 0.310 % |

## C

Production views: rot180, flipy; thresholds green ≥ 0.765, orange ≥ 0.665, red ≤ 0.27.

| Reading | Ink found at FPR 0.5 % | − production (paired) | AUC | AP | False ink by strokes |
|---|---|---|---|---|---|
| **production reading** | 0.362 ± 0.031 | +0.000 ± 0.000 | 0.903 | 0.799 | 0.14 % |
| **mean of the 20** | 0.348 ± 0.029 | -0.014 ± 0.011 | 0.902 | 0.798 | 0.12 % |
| mirror y | 0.343 ± 0.032 | -0.018 ± 0.012 | 0.903 | 0.798 | 0.17 % |
| rot 90 | 0.336 ± 0.029 | -0.025 ± 0.015 | 0.881 | 0.769 | 0.13 % |
| in-plane x1.15 | 0.336 ± 0.029 | -0.025 ± 0.017 | 0.883 | 0.785 | 0.18 % |
| rot 180 | 0.329 ± 0.030 | -0.033 ± 0.009 | 0.894 | 0.780 | 0.24 % |
| window +1 layer | 0.329 ± 0.027 | -0.033 ± 0.013 | 0.903 | 0.796 | 0.15 % |
| mirror x | 0.328 ± 0.026 | -0.034 ± 0.016 | 0.891 | 0.776 | 0.13 % |
| as rendered | 0.328 ± 0.029 | -0.034 ± 0.014 | 0.901 | 0.794 | 0.16 % |
| blur 0.8 px | 0.325 ± 0.029 | -0.037 ± 0.015 | 0.896 | 0.786 | 0.16 % |
| window +2 layers | 0.322 ± 0.026 | -0.040 ± 0.018 | 0.891 | 0.782 | 0.17 % |
| in-plane x0.9 | 0.318 ± 0.029 | -0.044 ± 0.019 | 0.893 | 0.780 | 0.18 % |
| in-plane x1.3 | 0.312 ± 0.028 | -0.050 ± 0.019 | 0.885 | 0.772 | 0.17 % |
| anti-transpose | 0.308 ± 0.028 | -0.054 ± 0.018 | 0.880 | 0.755 | 0.21 % |
| rot 270 | 0.306 ± 0.027 | -0.056 ± 0.016 | 0.889 | 0.768 | 0.14 % |
| window -1 layer | 0.302 ± 0.029 | -0.060 ± 0.019 | 0.892 | 0.781 | 0.21 % |
| transpose | 0.298 ± 0.029 | -0.064 ± 0.018 | 0.883 | 0.763 | 0.18 % |
| depth x0.85 | 0.294 ± 0.027 | -0.067 ± 0.018 | 0.893 | 0.779 | 0.18 % |
| depth x1.15 | 0.293 ± 0.026 | -0.069 ± 0.018 | 0.893 | 0.781 | 0.23 % |
| window -2 layers | 0.268 ± 0.029 | -0.093 ± 0.021 | 0.874 | 0.754 | 0.21 % |
| depth x1.25, in-plane x0.8 | 0.264 ± 0.027 | -0.098 ± 0.022 | 0.865 | 0.724 | 0.26 % |
| in-plane x0.8 | 0.262 ± 0.027 | -0.100 ± 0.024 | 0.873 | 0.734 | 0.23 % |

Automatic labels at the approach's own thresholds, all 8 items (areas pooled in mm²; *beyond* = wrong ink more than 0.1 mm from labelled ink; F*k* = green where at least *k* of the 20 views are green, red where at least *k* are red and none green):

| Reading | Green found | Green wrong (beyond 0.1 mm) | Green wrong mm² by distance ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 | Orange found / wrong | Red found | Red wrong (edge / inside mm²) |
|---|---|---|---|---|---|---|
| **production reading** | 28.1 % (72.6 mm²) | 1.21 % (0.41 %) | 0.58 / 0.07 / 0.06 / 0.16 | 58.3 % / 8.4 % | 16.1 % (162.0 mm²) | 0.016 % (0.01 / 0.01) |
| **mean of the 20** | 24.3 % (62.4 mm²) | 0.67 % (0.08 %) | 0.37 / 0.02 / 0.01 / 0.02 | 55.7 % / 7.2 % | 17.9 % (180.8 mm²) | 0.227 % (0.15 / 0.26) |
| F1 | 43.0 % (115.9 mm²) | 5.37 % (2.57 %) | 3.24 / 1.17 / 0.51 / 1.30 | – | 37.3 % (378.6 mm²) | 0.793 % (1.45 / 1.56) |
| F5 | 32.6 % (85.0 mm²) | 2.07 % (0.84 %) | 1.05 / 0.21 / 0.07 / 0.43 | – | 21.6 % (218.6 mm²) | 0.377 % (0.35 / 0.47) |
| F10 | 27.5 % (71.0 mm²) | 1.09 % (0.32 %) | 0.55 / 0.04 / 0.03 / 0.16 | – | 14.8 % (148.7 mm²) | 0.115 % (0.04 / 0.13) |
| F15 | 22.7 % (58.1 mm²) | 0.51 % (0.03 %) | 0.28 / 0.01 / 0.00 / 0.01 | – | 9.1 % (91.5 mm²) | 0.000 % (0.00 / 0.00) |
| F20 | 12.8 % (32.8 mm²) | 0.17 % (0.00 %) | 0.06 / 0.00 / 0.00 / 0.00 | – | 2.3 % (23.6 mm²) | 0.000 % (0.00 / 0.00) |

Per group, green / red found and wrong:

| Reading | Group | Green found / wrong (beyond) | Red found / wrong |
|---|---|---|---|
| **production reading** | six ESRF items | 15.9 % / 3.60 % (0.80 %) | 13.2 % / 0.033 % |
| **production reading** | Paris 4 w02 | 32.9 % / 0.75 % (0.33 %) | 18.1 % / 0.008 % |
| **mean of the 20** | six ESRF items | 12.8 % / 2.92 % (0.33 %) | 14.3 % / 0.659 % |
| **mean of the 20** | Paris 4 w02 | 28.8 % / 0.27 % (0.04 %) | 20.4 % / 0.015 % |
| F10 | six ESRF items | 15.3 % / 4.11 % (0.87 %) | 10.3 % / 0.395 % |
| F10 | Paris 4 w02 | 32.3 % / 0.51 % (0.21 %) | 17.8 % / 0.001 % |
| F15 | six ESRF items | 11.1 % / 2.56 % (0.19 %) | 5.2 % / 0.001 % |
| F15 | Paris 4 w02 | 27.2 % / 0.18 % (0.00 %) | 11.8 % / 0.000 % |

The mean of the 20 at its own thresholds (C's rule: green / orange real errors per group no larger a share than the production reading's at its thresholds; red at least as pure on every item); pixels pooled:

| Chosen on | Thresholds g / o / r | Evaluated on | Mean20 green found / wrong / real | Production green | Mean20 red found / wrong | Production red |
|---|---|---|---|---|---|---|
| all items | 0.76 / 0.65 / 0.25 | all 8 items | 26.1 % / 0.95 % / 0.29 % | 27.2 % / 1.21 % / 0.45 % | 6.6 % / 0.000 % | 14.6 % / 0.018 % |
| the other scrolls | 0.76 / 0.65 / 0.25 | Fragment 6 | 9.9 % / 3.69 % / 0.93 % | 10.5 % / 3.81 % / 1.44 % | 2.3 % / 0.000 % | 12.9 % / 0.002 % |
| the other scrolls | 0.76 / 0.65 / 0.25 | PHerc0139 | 24.3 % / 5.87 % / 0.76 % | 29.6 % / 8.01 % / 0.93 % | 2.8 % / 0.000 % | 10.9 % / 0.000 % |
| the other scrolls | 0.76 / 0.65 / 0.265 | PHerc0814 | 24.8 % / 0.01 % / 0.00 % | 28.2 % / 0.33 % / 0.00 % | 14.2 % / 9.829 % | 16.5 % / 0.557 % |
| the other scrolls | 0.755 / 0.65 / 0.25 | PHerc1667 | 19.1 % / 7.86 % / 0.98 % | 16.0 % / 2.14 % / 0.00 % | 8.4 % / 0.000 % | 16.5 % / 0.000 % |
| the other scrolls | 0.76 / 0.64 / 0.25 | Paris 4 w02 | 29.8 % / 0.53 % / 0.24 % | 30.8 % / 0.81 % / 0.39 % | 8.7 % / 0.000 % | 15.4 % / 0.011 % |

## D

Production views: base, rs1.25_0.8, rot180; thresholds green ≥ 0.75, orange ≥ 0.615, red ≤ 0.26.

| Reading | Ink found at FPR 0.5 % | − production (paired) | AUC | AP | False ink by strokes |
|---|---|---|---|---|---|
| **production reading** | 0.380 ± 0.033 | +0.000 ± 0.000 | 0.895 | 0.781 | 0.09 % |
| window -2 layers | 0.356 ± 0.030 | -0.024 ± 0.019 | 0.904 | 0.789 | 0.18 % |
| **mean of the 20** | 0.355 ± 0.035 | -0.024 ± 0.014 | 0.905 | 0.792 | 0.20 % |
| window +2 layers | 0.346 ± 0.032 | -0.034 ± 0.018 | 0.898 | 0.786 | 0.18 % |
| window -1 layer | 0.337 ± 0.032 | -0.043 ± 0.022 | 0.905 | 0.791 | 0.21 % |
| rot 270 | 0.330 ± 0.033 | -0.050 ± 0.020 | 0.897 | 0.778 | 0.23 % |
| window +1 layer | 0.329 ± 0.033 | -0.051 ± 0.020 | 0.900 | 0.780 | 0.26 % |
| as rendered | 0.321 ± 0.034 | -0.059 ± 0.022 | 0.902 | 0.782 | 0.27 % |
| mirror x | 0.320 ± 0.035 | -0.060 ± 0.020 | 0.886 | 0.768 | 0.25 % |
| blur 0.8 px | 0.316 ± 0.034 | -0.064 ± 0.021 | 0.896 | 0.769 | 0.29 % |
| in-plane x0.9 | 0.315 ± 0.031 | -0.064 ± 0.019 | 0.880 | 0.755 | 0.16 % |
| anti-transpose | 0.310 ± 0.031 | -0.070 ± 0.019 | 0.893 | 0.768 | 0.31 % |
| rot 180 | 0.309 ± 0.034 | -0.071 ± 0.020 | 0.892 | 0.760 | 0.18 % |
| in-plane x0.8 | 0.309 ± 0.030 | -0.071 ± 0.024 | 0.855 | 0.730 | 0.11 % |
| depth x0.85 | 0.305 ± 0.032 | -0.074 ± 0.023 | 0.888 | 0.763 | 0.25 % |
| rot 90 | 0.304 ± 0.030 | -0.076 ± 0.021 | 0.894 | 0.774 | 0.13 % |
| transpose | 0.301 ± 0.036 | -0.079 ± 0.026 | 0.906 | 0.784 | 0.19 % |
| in-plane x1.15 | 0.298 ± 0.039 | -0.082 ± 0.028 | 0.893 | 0.768 | 0.25 % |
| in-plane x1.3 | 0.298 ± 0.035 | -0.082 ± 0.025 | 0.889 | 0.767 | 0.22 % |
| mirror y | 0.294 ± 0.034 | -0.086 ± 0.024 | 0.883 | 0.754 | 0.28 % |
| depth x1.15 | 0.289 ± 0.040 | -0.090 ± 0.030 | 0.892 | 0.768 | 0.32 % |
| depth x1.25, in-plane x0.8 | 0.276 ± 0.029 | -0.104 ± 0.025 | 0.839 | 0.695 | 0.15 % |

Automatic labels at the approach's own thresholds, all 8 items (areas pooled in mm²; *beyond* = wrong ink more than 0.1 mm from labelled ink; F*k* = green where at least *k* of the 20 views are green, red where at least *k* are red and none green):

| Reading | Green found | Green wrong (beyond 0.1 mm) | Green wrong mm² by distance ≤0.1 / 0.1–0.25 / 0.25–0.5 / >0.5 | Orange found / wrong | Red found | Red wrong (edge / inside mm²) |
|---|---|---|---|---|---|---|
| **production reading** | 32.5 % (83.8 mm²) | 1.26 % (0.32 %) | 0.79 / 0.09 / 0.00 / 0.18 | 64.0 % / 10.5 % | 3.0 % (30.0 mm²) | 0.000 % (0.00 / 0.00) |
| **mean of the 20** | 32.9 % (84.8 mm²) | 1.07 % (0.27 %) | 0.68 / 0.06 / 0.00 / 0.17 | 64.7 % / 9.7 % | 2.9 % (29.7 mm²) | 0.000 % (0.00 / 0.00) |
| F1 | 51.3 % (138.3 mm²) | 5.38 % (2.23 %) | 4.34 / 1.23 / 0.57 / 1.30 | – | 9.8 % (99.2 mm²) | 0.746 % (0.39 / 0.35) |
| F5 | 41.8 % (109.3 mm²) | 2.54 % (1.00 %) | 1.69 / 0.46 / 0.04 / 0.58 | – | 4.9 % (48.8 mm²) | 0.000 % (0.00 / 0.00) |
| F10 | 36.9 % (95.7 mm²) | 1.70 % (0.51 %) | 1.14 / 0.25 / 0.00 / 0.23 | – | 2.9 % (29.5 mm²) | 0.000 % (0.00 / 0.00) |
| F15 | 31.8 % (81.9 mm²) | 1.15 % (0.31 %) | 0.69 / 0.10 / 0.00 / 0.15 | – | 1.4 % (13.8 mm²) | 0.000 % (0.00 / 0.00) |
| F20 | 19.6 % (50.0 mm²) | 0.31 % (0.11 %) | 0.10 / 0.00 / 0.00 / 0.05 | – | 0.1 % (1.3 mm²) | 0.000 % (0.00 / 0.00) |

Per group, green / red found and wrong:

| Reading | Group | Green found / wrong (beyond) | Red found / wrong |
|---|---|---|---|
| **production reading** | six ESRF items | 13.4 % / 5.17 % (1.21 %) | 1.6 % / 0.000 % |
| **production reading** | Paris 4 w02 | 39.8 % / 0.72 % (0.19 %) | 4.0 % / 0.000 % |
| **mean of the 20** | six ESRF items | 13.7 % / 4.32 % (0.80 %) | 1.7 % / 0.000 % |
| **mean of the 20** | Paris 4 w02 | 40.4 % / 0.63 % (0.20 %) | 3.8 % / 0.000 % |
| F10 | six ESRF items | 17.5 % / 5.92 % (1.72 %) | 1.4 % / 0.000 % |
| F10 | Paris 4 w02 | 44.4 % / 1.02 % (0.31 %) | 4.0 % / 0.000 % |
| F15 | six ESRF items | 13.2 % / 4.77 % (1.08 %) | 0.6 % / 0.000 % |
| F15 | Paris 4 w02 | 39.0 % / 0.65 % (0.21 %) | 1.9 % / 0.000 % |

The mean of the 20 at its own thresholds (C's rule: green / orange real errors per group no larger a share than the production reading's at its thresholds; red at least as pure on every item); pixels pooled:

| Chosen on | Thresholds g / o / r | Evaluated on | Mean20 green found / wrong / real | Production green | Mean20 red found / wrong | Production red |
|---|---|---|---|---|---|---|
| all items | 0.755 / 0.615 / 0.26 | all 8 items | 29.4 % / 0.81 % / 0.26 % | 32.2 % / 1.18 % / 0.32 % | 2.6 % / 0.000 % | 2.7 % / 0.000 % |
| the other scrolls | 0.755 / 0.635 / 0.26 | Fragment 6 | 9.3 % / 5.28 % / 1.29 % | 11.2 % / 5.80 % / 1.68 % | 0.1 % / 0.000 % | 0.1 % / 0.000 % |
| the other scrolls | 0.755 / 0.615 / 0.26 | PHerc0139 | 8.1 % / 0.00 % / 0.00 % | 6.2 % / 0.00 % / 0.00 % | 10.2 % / 0.000 % | 4.0 % / 0.000 % |
| the other scrolls | 0.755 / 0.615 / 0.26 | PHerc0814 | 21.9 % / 0.00 % / 0.00 % | 22.3 % / 0.00 % / 0.00 % | 10.3 % / 0.000 % | 15.3 % / 0.000 % |
| the other scrolls | 0.755 / 0.615 / 0.265 | PHerc1667 | 13.6 % / 5.59 % / 0.00 % | 19.9 % / 11.53 % / 1.79 % | 18.7 % / 3.110 % | 9.3 % / 0.000 % |
| the other scrolls | 0.745 / 0.605 / 0.26 | Paris 4 w02 | 42.1 % / 0.78 % / 0.26 % | 38.3 % / 0.72 % / 0.22 % | 3.2 % / 0.000 % | 3.3 % / 0.000 % |

