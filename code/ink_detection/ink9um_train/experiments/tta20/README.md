# tta20: A–D through 20 test-time views on the held-out evaluation items (2026-10-24)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

The question: for each approach A, B, C and D, how the average of many test-time views, and the automatic labels it
gives, perform on the held-out data all approaches were judged on, including the false positives within and beyond the
strokes' fringe; the same 20 views for every approach; forward reading only (no depth-reversed pass). Run on a RTX A4500 within one hour, `tta20.py` (inference, scoring), `format_tta20.py` (tables), `combo_search.py` (the
combination search, started at the end; see below).

## Process
| step | what |
|---|---|
| data | the 8 sentinel items (`../../../../ink_detection_iteration/docs/METRICS.md` §1: Fragment 6, the official regions of PHerc0139 / 0814 / 1667, the survey-scan renders of 0139 and 0814, Paris 4 w02 fine and Diamond), each part's own sentinel render, scored on its render box as `depth_score` scores it (depth_search's stored `data` and `meta` archives) |
| models | A, B, C, D as stored (the release's `models/`) |
| views | the same 20 for all: the 8 symmetries of the square; in-plane ×0.8 / 0.9 / 1.15 / 1.3; depth ×1.25 with in-plane ×0.8; depth ×0.85 / ×1.15; the 17-layer window moved −2 / −1 / +1 / +2 layers; blur 0.8 px per layer (`ink_detection_iteration` `ink9um_infer.py`) |
| readings | each view alone; the approach's production reading (its own views: A, B as rendered + rot 180; C rot 180 + mirror y; D as rendered + depth ×1.25 / in-plane ×0.8 + rot 180), the mean of their probabilities; the mean of the 20; F of the 20 (labels only) |
| maps | every view on every part (float16), kept with the study's data, so any other combination can be scored without inference |

## Metrics
| metric | meaning |
|---|---|
| ink found at FPR 0.5 % | per item, the share of the labelled ink above the threshold that marks 0.5 % of the labelled no-ink papyrus; the mean over the 8 items ± the 1 mm block bootstrap SE (draws fixed per item, so differences are paired). The production readings reproduce the recorded numbers (A 0.323, B 0.284, C 0.362) |
| AUC / AP | ranking over the whole range, item means |
| green / orange / red | the approach's own rules and thresholds (green ≥ / orange ≥ on the probability smoothed 0.05 mm, red ≤ on its maximum within ±0.27 mm) |
| found / wrong | the share of the labelled ink (red: no-ink) a label marks correctly / the share of its marks that are the other class; areas pooled in mm² |
| fringe / beyond | wrong ink marks within 0.1 mm of labelled ink (the stroke's edge, partly the hand-traced label's own) / farther (real errors); also binned 0.1–0.25, 0.25–0.5, > 0.5 mm |
| red edge / inside | wrong no-ink marks at a stroke's edge (≤ 0.1 mm from no-ink) / inside a stroke |
| F*k* | green where at least *k* of the 20 views mark green, red where at least *k* mark red and none green |
| own thresholds | the mean of the 20 is calibrated differently, so it is also read at its own thresholds: the loosest green / orange at which its real errors are no larger a share than the production reading's at its thresholds, per group (six ESRF items, Paris 4); red the loosest at least as pure on every item (C's label-study rule); on all items, and leaving each scroll out (chosen on the others, scored on it) |

## Results (`results/tta20.md` has every view, group and fold; `results/<X>_scores.json` the numbers)

| | A | B | C | D |
|---|---|---|---|---|
| ink found, production reading | 0.323 | 0.284 | 0.362 | **0.380** |
| ink found, mean of the 20 | **0.349** (+0.026 ± 0.011) | 0.294 (+0.010 ± 0.009) | 0.348 (−0.014 ± 0.011) | 0.355 (−0.024 ± 0.014) |
| best single view | rot 90 0.318 | transpose 0.275 | mirror y 0.343 | window −2 layers 0.356 |
| green at the approach's thresholds, production: found / wrong (beyond) | 30.7 % / 1.44 % (0.52 %) | 17.0 % / 0.62 % (0.27 %) | 28.1 % / 1.21 % (0.41 %) | 32.5 % / 1.26 % (0.32 %) |
| … mean of the 20 | 27.1 % / 0.53 % (0.06 %) | 14.4 % / 0.20 % (0.00 %) | 24.3 % / 0.67 % (0.08 %) | 32.9 % / 1.07 % (0.27 %) |
| green of the mean of the 20 at its own threshold (production's purity), pixels pooled | **37.2 %** at 0.715 (production 29.7 %) | **21.9 %** at 0.715 (production 15.3 %) | 26.1 % at 0.76 (production 27.2 %) | 29.4 % at 0.755 (production 32.2 %) |
| red at the approach's thresholds, production → mean of the 20: found / wrong | 23.2 % / 0.25 % → 23.5 % / 0.07 % | 16.2 % / 0.16 % → 17.8 % / 0.25 % | 16.1 % / 0.02 % → 17.9 % / 0.23 % | 3.0 % / 0.00 % → 2.9 % / 0.00 % |
| F ≥ 15 of 20 views: green found / wrong (beyond) | 24.3 % / 0.46 % (0.04 %) | 11.6 % / 0.11 % (0.00 %) | 22.7 % / 0.51 % (0.03 %) | 31.8 % / 1.15 % (0.31 %) |

- **A and B gain from averaging the 20 views; C and D do not.**
  - A's mean finds +0.026 ± 0.011 more ink at FPR 0.5 % (2.4 SE).
  - At production's purity its green covers 37 % of the labelled ink against 30 %.
  - At A's own thresholds the mean's green is 3× cleaner (0.53 % wrong against 1.44 %) and its red 3× (0.07 % against 0.25 %).
  - B gains the most in labels: 22 % against 15 % green at equal purity.
  - C's own 2-view reading is already its best; its mean is purer at C's thresholds but finds less, and needs a stricter red.
  - D's 3-view production reading is its best (0.380); its mean finds −0.024 ± 0.014 less, and its labels match production's at best. D's red stays near 3 % of the no ink in every reading (its 0.26 threshold).
- **No single view beats the production reading.** Averaging many views is what helps. The worst views are the window moved down 2 layers and depth rescaling (A: 0.245–0.265). For D the depth window shifts are its best single views (−2 layers 0.356).
- **Held out:** leaving each scroll out, A's mean keeps more green than production on Fragment 6 (16.8 % vs 11.8 %), PHerc0814, PHerc1667 and Paris 4 (42.3 % vs 33.9 %), less on PHerc0139 (21.4 % vs 24.3 %, with fewer real errors). B's mean finds more green than production on every held-out scroll (e.g. Fragment 6 10.6 % vs 7.1 %, PHerc1667 11.2 % vs 3.6 %, the latter with 1.3 % real errors against none).
- **F by agreement:** requiring ≥ 15 of 20 views gives almost error-free green (A 0.04 %, B and C ≤ 0.03 % beyond the fringe) at 75–80 % of the production green's coverage for A–C; D's F ≥ 15 keeps its production purity and coverage.
- **Combination search** (which subset of views gives the most green at production's purity): only its first two greedy steps ran before the machine was released (`results/combo_logs_partial.txt`): A blur 0.8 + in-plane ×0.8 35.6 % (its mean of 20: 37.2 %); B depth ×1.25 / in-plane ×0.8 + transpose 26.2 % (its mean of 20: 21.9 %). The full search runs on CPU from the stored maps (`combo_search.py`; ~62 GB RAM was too little for 8 workers beside the scoring: use ≥ 128 GB or fewer workers).
