# E: the mean of A, B, C and D

No weights of its own. Per pixel, the mean of A, B, C and D's probabilities, each the mean of its own forward views
(A, B: plain + 180°; C: 180° + vertical flip; D: plain + depth ×1.25 / in-plane ×0.8 + 180°): 9 passes. Its decoy is the
same mean of their depth-reversed views. In the iterative pipeline it is remade from its members' newest maps whenever
an iteration fine-tunes one of them, and is never fine-tuned (`approaches.write_combined`).

| | |
|---|---|
| Ink found at FPR 0.5 %, 8 held-out items | **0.366 ± 0.030** (AUC 0.920, AP 0.821); held out by scroll 0.366 |
| Thresholds as delivered | green ≥ 0.70, orange ≥ 0.60, red ≤ 0.30 (the rounding of the leave-one-scroll-out choices green 0.66–0.72, orange 0.55–0.60, red 0.30–0.33) |
| Green / red at those thresholds | 40.6 % of the ink at 98.1 % correct (A: 30.8 %, 98.5 %); 31.6 % of the no ink at 99.86 % correct (A: 23.6 %, 99.67 %) ¹ |
| By C's rule against A's purity | green ≥ 0.695: 41.8 % found, 2.07 % wrong, 0.39 % beyond 0.1 mm (thresholds chosen held out: 46.2 %); red ≤ 0.315: 38.7 % / 0.25 % |
| Better red from the same 9 passes | the median of A–D (the mean of the middle two), its maximum within ± 0.27 mm ≤ 0.31: 40.3 % / 0.19 % |

¹ On the re-rendered items of its own evaluation (`code/ink_detection/ink9um_train/experiments/ensemble_labels/`),
pooled in mm²; detection there 0.364, +0.041 ± 0.018 over A on the same pixels. Per scroll E holds A's purity except
PHerc1667's green (87.4 % correct against A's 91.2 %).

`approach.yaml`: its config entry. A learned linear combiner of A–D matched the plain mean; a learned convolutional
combiner fitted its training scrolls and failed held out.
