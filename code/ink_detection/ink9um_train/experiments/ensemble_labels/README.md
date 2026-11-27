# ensemble_labels: A, B, C and D combined for the automatic labels (2026-10-12)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Answer.** The plain mean of the four approaches' probabilities gives 1.5× A's green at the same pooled rate of real
errors, and more and purer red. It is read with A's rule structure: green / orange on the probability smoothed
0.05 mm, red on its maximum within ±0.27 mm, with its own thresholds of about 0.68 / 0.57 / 0.31, set to A's purity.
Learned combiners do no better (Results). At the author's round thresholds 0.70 / 0.60 / 0.30 it is production approach E ("Approach E"), which keeps A's purity on every scroll but PHerc1667's green.

**Question.** Can a combination of the four approaches give more automatic labels than A alone at A's purity: more
green (almost certain ink) with no more wrong green, orange and red? The question: let a model learn the
combination from the approaches' readings (nothing hand-made, such as their disagreement, is given to it), fitted and
judged leaving one scroll out, at depth 0 only.

## Process

1. **Inputs, per pixel** (depth 0, depth_search's maps, the 8 sentinel items on their render boxes): every production
   view of each approach read forward and depth-reversed (A 2, B 2, C 2, D 3 views: 18 maps, as log-odds) and the
   surface mask.
2. **Combiners**, from nothing learned to the most learned:
   - **mean**: the mean of the four approaches' probabilities (only the thresholds are fitted);
   - **linear**: per-pixel logistic regression on the 18 maps (19 weights + bias): how much to trust each model and view,
     its reversed reading included;
   - **conv**: a small fully convolutional net (about 13k weights; 1×1 in, five residual 3×3 blocks at dilations 1–16,
     receptive field 63 px ≈ 0.6 mm; 1,500 steps of AdamW on 192-px crops, the loss on their centre, random turns and
     flips, every scroll drawn equally often): how it uses the neighbourhood and the models together is learned.
3. **Leave one scroll out** (Fragment 6, PHerc0139, PHerc0814, PHerc1667, Paris 4 w02): each fold's combiner is
   trained on the other four scrolls. Its thresholds come from out-of-fold predictions on those four (an inner
   leave-one-scroll-out: each inner model trained on three, predicting the fourth). The held-out scroll is never used
   for weights or thresholds.
4. **Tiers**, two ways on the combined probability *p*:
   - **raw**: green *p* ≥ g, orange band o ≤ *p* < g, red *p* ≤ r;
   - **A's rule structure**: green / orange on *p* smoothed 0.05 mm, red on its maximum within ±0.27 mm (A's
     production rules, applied to the combiner's output).
5. **Thresholds**: per fold, the loosest at which each tier is at least as pure as A's production tier on the fold's
   training scrolls, every scroll weighing the same. So a combiner wins only by covering more at A's purity.

## Metrics

The terms of depth_search's label tables (`../depth_search/README.md`, "Metrics"):

| Metric | Meaning |
|---|---|
| correct / wrong | of the pixels a label marks, the share right and wrong (100 %) |
| fringe / beyond | wrong ink marks within 0.1 mm of labelled ink (the stroke's edge, partly the label's own) / farther (> 0.5 mm in brackets: ink where no stroke is near) |
| covers | the share of all labelled ink (red: no-ink) a label marks correctly |
| ink found at FPR 0.5 % | detection: the combined probability against the same combiner on swapped forward / reversed maps (its decoy), paired against A |
| decoy green | green the combiner marks on its decoy (should stay near 0) |

## Results (`results/ensemble.md`: every combiner, scroll and fold threshold)

All 8 items, each scored by the fold that left its scroll out (the combiners in A's rule structure; the raw tiers
give the same green and a weaker red):

| | A alone | **Mean of A–D** | Learned linear | Learned conv net |
|---|---|---|---|---|
| Green: correct / wrong | 98.6 / 1.4 % | 97.1 / 2.9 % | 97.6 / 2.4 % | 90.7 / 9.3 % |
| Green wrong beyond the 0.1 mm fringe | 0.5 % | 0.6 % | 0.6 % | 7.8 % |
| **Green covers** | 29.8 % of the ink | **45.1 %** | 42.2 % | 5.6 % |
| Orange band: correct; covers | 82.6 %; 31.3 % | 75.4 %; 21.1 % | 78.7 %; 21.1 % | 83.5 %; 38.3 % |
| Red: correct; covers | 99.62 %; 22.2 % of the no-ink | **99.78 %; 32.4 %** | 99.03 %; 5.6 % | 91.2 %; 0.7 % |
| Ink found at FPR 0.5 % (− A, paired) | 0.323 | 0.364 (+0.041 ± 0.018) | 0.368 (+0.045 ± 0.016) | 0.199 (−0.124 ± 0.028) |
| Green on the decoy | 4.6 mm² | 2.3 mm² | 2.6 mm² | 4.8 mm² |

(This table pools pixels across items of different pitches; the per-scroll table below pools mm², hence the small
differences in the "All 8" rows.)

**Per held-out scroll, A against the mean of A–D** (areas in mm²; *beyond* = wrong marks more than 0.1 mm from a
labelled stroke; *covers* = the share of the scroll's labelled ink, or no-ink for red, marked correctly):

| Scroll (labelled ink / no-ink) | | Green: marked, correct %, wrong (beyond) | Green covers | Orange band: correct %, covers | Red: marked, correct %, wrong | Red covers | Ink found at FPR 0.5 % |
|---|---|---|---|---|---|---|---|
| Fragment 6 (44.7 / 342.6 mm²) | A | 5.5 mm², 97.9 %, 0.12 (0.00) | 12.1 % | 82.6 %, 33.3 % | 76.3 mm², 99.5 %, 0.37 | 22.1 % | 0.359 |
| | mean | 11.0 mm², 95.4 %, 0.51 (0.03) | **23.5 %** | 77.5 %, 22.9 % | 133.7 mm², 99.8 %, 0.32 | **38.9 %** | 0.349 |
| PHerc0139, region + survey (7.6 / 25.2) | A | 1.9 mm², 94.9 %, 0.10 (0.01) | 24.0 % | 70.7 %, 30.4 % | 3.7 mm², 100 %, 0 | 14.9 % | 0.241 |
| | mean | 2.5 mm², **88.8 %**, 0.28 (0.03) | 28.7 % | 72.4 %, 14.3 % | 5.3 mm², 100 %, 0 | 21.2 % | 0.238 |
| PHerc0814, region + survey (10.8 / 18.0) | A | 3.3 mm², 93.9 %, 0.20 (0.10) | 28.6 % | 71.1 %, 15.2 % | 1.8 mm², 100 %, 0 | 9.7 % | 0.275 |
| | mean | 3.1 mm², 100 %, 0.00 (0.00) | 29.0 % | 85.1 %, 15.6 % | 5.1 mm², **95.9 %**, 0.21 | 27.2 % | 0.410 |
| PHerc1667, region (8.1 / 27.1) | A | 1.9 mm², 91.2 %, 0.16 (0.04) | 21.0 % | 63.7 %, 25.9 % | 5.8 mm², 100 %, 0 | 21.4 % | 0.176 |
| | mean | 2.7 mm², **84.9 %**, 0.40 (0.14) | 28.0 % | 58.6 %, 8.6 % | 6.8 mm², 100 %, 0 | 25.2 % | 0.171 |
| Paris 4 w02, fine + Diamond (183.8 / 593.8) | A | 67.1 mm², 99.0 %, 0.64 (0.29) | 36.1 % | 83.4 %, 32.0 % | 151.0 mm², 99.7 %, 0.41 | 25.4 % | 0.510 |
| | mean | 101.2 mm², 97.6 %, 2.39 (0.49) | **53.7 %** | 74.0 %, 21.1 % | 192.3 mm², 99.9 %, 0.19 | **32.3 %** | 0.548 |
| **All 8** (255.0 / 1006.7) | A | 79.7 mm², 98.5 %, 1.22 (0.44) | 30.8 % | 81.8 %, 31.2 % | 238.5 mm², 99.67 %, 0.78 | 23.6 % | 0.323 |
| | mean | 120.4 mm², 97.0 %, 3.58 (0.69) | **45.8 %** | 74.7 %, 20.6 % | 343.2 mm², 99.79 %, 0.72 | **34.0 %** | 0.364 |

What "less pure on some scrolls" amounts to:
- **PHerc0139:** 0.18 mm² more wrong green, almost all of it the fringe right at the strokes (only 0.02 mm² more beyond
  0.1 mm).
- **PHerc1667:** 0.10 mm² more wrong green beyond the fringe, a few small blobs where no stroke is labelled. This is
  the one real loss of ink purity.
- **PHerc0814:** green is cleaner than A's, but red marks 0.21 mm² of labelled ink as no ink (0.12 at strokes' edges,
  0.09 inside strokes), where A's much smaller red marks none.

These regions hold 4–11 mm² of ink each, so a few tenths of a mm² move their percentages by 5–6 points. On the two
large items, which hold 90 % of the ink, the mean doubles Fragment 6's green and adds half again to Paris 4's, with
0.03 and 0.49 mm² of real errors.

**The mean's orange band** is less pure and covers less (74.7 % correct, 21 % of the ink, against 81.8 %, 31 %),
because its green takes the band's most certain pixels.

The mean's thresholds, chosen per fold, agree closely: green 0.66–0.72 on the mean probability smoothed 0.05 mm,
orange 0.55–0.60, red 0.30–0.33 on its maximum within ±0.27 mm.

**Conclusions:**
1. **The plain mean of A, B, C and D gives the most labels.** Pooled, its green covers 45 % of the ink against A's
   30 %, with the same real errors (0.6 % of marks beyond the fringe; the extra wrong marks are the strokes' fringe).
   Its red is purer and covers more (99.78 %, 32 % of the no-ink). It also detects more (+0.041 ± 0.018) and marks less
   green on its decoy.
2. **It does not hold on every scroll, by small areas.** Its green is less pure on two small regions (PHerc0139:
   the fringe; PHerc1667: 0.1 mm² more stray ink), and its red marks 0.21 mm² of ink on PHerc0814. This repeats the
   label study's finding that no average held on every held-out scroll (METRICS.md §5.3).
3. **Learning the combination does not beat the mean.** The linear combiner matches it in green and detection, but its
   red barely marks. The conv net fits its training scrolls (training loss 0.08–0.12 against the linear's 0.21–0.37)
   and fails on the held-out ones: it learns the scrolls, not ink.
4. **Cost:** the mean needs all four approaches' readings, 9 passes per depth direction against A's 2.
5. **Adopted as approach E** (2026-10-12) at round thresholds 0.70 / 0.60 / 0.30; see "Approach E" below.

## Approach E (production, 2026-10-12)

**What it is.** The mean of A, B, C and D at round thresholds, the author's rounding of the fold choices above:
- **Its probability:** the mean of the four approaches' probabilities, each the mean of its forward views. Its decoy is
  the same of their depth-reversed views.
- **Its rules:** A's rule structure. Green: the mean smoothed 0.05 mm ≥ 0.70. Orange band: ≥ 0.60. Red: the maximum
  within ±0.27 mm ≤ 0.30.
- **In production:** iteration 0 of `../../../../ink_detection_iteration` (config `references` E). It has no model
  and is never fine-tuned.

Measured by `approach_e.py` (`results/approach_e.json`) on all 8 items against A at its own thresholds (areas in mm²;
*beyond* = wrong marks more than 0.1 mm from a labelled stroke):

| Scroll (labelled ink) | | Green: marked, correct, wrong (beyond) | Green covers | Orange band: correct, covers | Red: marked, correct, wrong | Red covers | Ink found at FPR 0.5 % |
|---|---|---|---|---|---|---|---|
| Fragment 6 (44.7 mm²) | A | 5.5, 97.9 %, 0.12 (0.00) | 12.1 % | 82.6 %, 33.3 % | 76.2, 99.5 %, 0.37 | 22.1 % | 0.359 |
| | E | 8.9, 96.5 %, 0.31 (0.00) | **19.2 %** | 82.4 %, 20.8 % | 124.9, 99.8 %, 0.29 | **36.4 %** | 0.349 |
| PHerc0139, region + survey (7.6) | A | 1.9, 94.9 %, 0.10 (0.01) | 24.0 % | 70.7 %, 30.4 % | 3.7, 100 %, 0 | 14.9 % | 0.241 |
| | E | 1.9, 93.8 %, 0.12 (0.01) | 23.2 % | 72.4 %, 19.8 % | 4.3, 100 %, 0 | 17.1 % | 0.238 |
| PHerc0814, region + survey (10.8) | A | 3.3, 93.9 %, 0.20 (0.10) | 28.6 % | 71.1 %, 15.2 % | 1.8, 100 %, 0 | 9.7 % | 0.275 |
| | E | 3.4, 100 %, 0 (0) | 30.9 % | 86.1 %, 10.4 % | 3.4, 100 %, 0 | **19.1 %** | **0.410** |
| PHerc1667, region (8.1) | A | 1.9, 91.2 %, 0.16 (0.04) | 21.0 % | 63.7 %, 25.9 % | 5.8, 100 %, 0 | 21.4 % | 0.176 |
| | E | 2.0, **87.4 %**, 0.25 (0.06) | 21.8 % | 65.5 %, 13.3 % | 6.3, 100 %, 0 | 23.4 % | 0.171 |
| Paris 4 w02, fine + Diamond (183.8) | A | 67.1, 99.0 %, 0.64 (0.29) | 36.1 % | 83.4 %, 32.0 % | 151.0, 99.7 %, 0.41 | 25.4 % | 0.510 |
| | E | 89.3, 98.5 %, 1.31 (0.32) | **47.9 %** | 82.6 %, 20.2 % | 179.7, 99.9 %, 0.16 | 30.2 % | 0.548 |
| **All 8** (255.0) | A | 79.7, 98.5 %, 1.22 (0.44) | 30.8 % | 81.8 %, 31.2 % | 238.5, 99.67 %, 0.78 | 23.6 % | 0.323 |
| | E | 105.5, 98.1 %, 2.00 (0.39) | **40.6 %** | 81.9 %, 19.7 % | 318.8, 99.86 %, 0.44 | **31.6 %** | **0.364** (+0.041 ± 0.018) |

- **The rounding helps.** Green at 0.70 (against the folds' ~0.68) and red at 0.30 (against ~0.31) are a little stricter.
  E keeps A's purity on every scroll except PHerc1667's green: 0.09 mm² more wrong, 0.02 mm² of it beyond the fringe.
  PHerc0814's red, which slipped at the fold thresholds, is now 100 % correct.
- **Ranking:** AUC / AP 0.924 / 0.825 against A's 0.910 / 0.807. It marks 1.3 mm² of green on its decoy, against A's
  4.6 mm².
- **The label-free cut is less reliable:** its true FDR at nominal 1 % is 9.4 % against A's 4.9 %.

## Reproduce

`python ensemble_fit.py` on a box holding depth_search's data (`/workspace/de`, restored from its stored
archives, `../depth_search/README.md`; `INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1
PYTHONPATH=src`), ~25 min on an RTX 3090 → `results/ensemble/ensemble.json`, the fitted combiners (`*.pt`) and the
held-out predictions (`preds/`); then `python format_ensemble.py <ensemble.json> results/ensemble.md`. Approach E:
`python approach_e.py results/approach_e.json` (same environment, ~4 min).
