# Supplementary: every metric

The detailed numbers behind [`README.md`](README.md). Every number is copied from the record named in §12 (PHerc1447's, §2, from the maps scored for
this release). Figures: [`supplementary/`](supplementary/README.md).

## 1. The held-out items (the sentinel)

Eight public labelled items, held out from the training of all five models with a 2 mm gap and a same-papyrus guard.
255 mm² of labelled ink and 1,008 mm² of labelled no ink; Fragment 6 and Paris 4 w02 (fine, Diamond) hold 90 % of the ink.

| Item | Format | Pitch | Scored | Ink share | Held out from |
|---|---|---|---|---|---|
| Fragment 6 | fragment, fine scan pooled | 9.596 µm | 387.4 mm² | 12 % | every model, the official `ink_9um` included |
| PHerc0139 w016 | official validation region, 2.4 µm scan pooled | 9.596 µm | 16.4 mm² | 23 % | every model |
| PHerc0814 46527 | official validation region, pooled | 9.596 µm | 14.8 mm² | 37 % | every model |
| PHerc1667 w029 | official validation region, pooled | 9.596 µm | 35.2 mm² | 23 % | every model |
| PHerc0139 w016 | survey-scan render (the prize scans' format) | 9.362 µm | 16.5 mm² | 23 % | every model |
| PHerc0814 46527 | survey-scan render | 9.362 µm | 14.9 mm² | 37 % | every model |
| Paris 4 w02 | fine scan pooled | 9.596 µm | 436.2 mm² | 24 % | A, B, C, D, D1 (the official corpus trained on it) |
| Paris 4 w02 | Diamond (DLS) render | 7.91 µm | 355.3 mm² | 24 % | A, B, C, D, D1 |

The first six are the **six ESRF items**, the only items no official 9 µm model trained on either. Nothing is at 8.64 µm;
the items are text-dense (12–37 % ink), prize sheets hold far less.

**The metric.** *Ink found at FPR 0.5 %*: per item, the threshold that marks 0.5 % of the labelled no-ink pixels as ink;
the share of the labelled ink above it. Every model gets the same false-ink budget; the summary is the mean over the 8
items ± a paired 1 mm block-bootstrap SE (draws fixed per item, so differences are paired). AUC / AP: item means.
Labels (§3): *found* = the share of the labelled class a tier marks, *wrong* = the share of its marks that are the other
class, pixels pooled over the items in mm²; *real errors* = wrong ink marks farther than 0.1 mm from any labelled stroke
(nearer ones are the stroke's fringe, partly the hand-traced label's own edge).

## 2. Detection

**One protocol** (forward reading; each part's own render and box, as `tta20` scores them; the production readings
reproduce the models' own evaluations within 0.002):

| Reading | Passes | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | w02 fine | w02 Diamond | **Mean (8)** | AUC / AP | Six ESRF items |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 2 | **0.364** | 0.218 | 0.223 | 0.169 | 0.249 | 0.318 | 0.596 | 0.444 | 0.323 ± 0.030 | 0.906 / 0.801 | 0.257 |
| B | 2 | 0.316 | 0.230 | 0.173 | 0.175 | 0.207 | 0.308 | 0.535 | 0.330 | 0.284 ± 0.030 | 0.892 / 0.775 | 0.235 |
| C | 2 | 0.320 | 0.210 | 0.367 | **0.278** | **0.310** | 0.398 | 0.613 | 0.399 | 0.362 ± 0.031 | 0.903 / 0.799 | 0.314 |
| D | 3 | 0.264 | **0.312** | **0.451** | 0.175 | 0.267 | **0.432** | 0.628 | 0.507 | **0.380 ± 0.033** | 0.895 / 0.781 | **0.317** |
| D1 | 20 | 0.282 | 0.302 | 0.394 | 0.221 | 0.191 | 0.333 | **0.652** | **0.513** | 0.361 ± 0.030 | **0.914 / 0.810** | 0.287 |
| E (A–D mean) | 9 | 0.354 | 0.253 | 0.399 | 0.174 | 0.231 | 0.423 | 0.636 | 0.459 | 0.366 ± 0.030 | 0.920 / 0.821 | 0.306 |
| E + D1 | 29 | 0.348 | 0.238 | 0.400 | 0.196 | 0.252 | 0.414 | 0.648 | 0.480 | 0.372 ± 0.031 | 0.928 / 0.834 | 0.308 |
| A20 + D20 (G2) | 40 | 0.338 | 0.291 | 0.447 | 0.189 | 0.259 | 0.411 | 0.653 | 0.491 | 0.385 ± 0.032 | 0.923 / 0.822 | 0.323 |
| C20 + D20 + D1 | 60 | 0.324 | 0.283 | 0.433 | 0.235 | 0.298 | 0.395 | 0.661 | 0.498 | 0.391 ± 0.031 | 0.926 / 0.832 | 0.328 |

"X20" = model X read through the 20 test-time views (§4). The six-item column is the mean of the recorded per-item values.

**PHerc1447 (8.64 µm), measured after every choice was made:** two windings of PHerc1447 with public human ink labels
(w058, w060 of the [PHerc. 1447 surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces):
their 24-layer renders of volume 20250521151220, read in reverse layer order as the dataset's own models read them;
scored inside the labels' certainty mask, 3.86 and 3.23 Mpx, 24 % and 26 % ink). No model trained on PHerc1447 (C's
label-free pretraining saw its CT). The same protocol and readings as above:

| Reading | w058 | w060 | **Mean (2)** | AUC / AP (mean) |
|---|---|---|---|---|
| A | 0.249 | 0.137 | 0.193 ± 0.020 | 0.779 / 0.643 |
| B | 0.214 | 0.125 | 0.169 ± 0.017 | 0.792 / 0.635 |
| C | 0.247 | 0.130 | 0.189 ± 0.022 | 0.811 / 0.673 |
| D | **0.314** | 0.166 | 0.240 ± 0.018 | 0.793 / 0.673 |
| D1 | 0.259 | 0.163 | 0.211 ± 0.020 | 0.818 / 0.692 |
| E (A–D mean) | 0.301 | **0.185** | **0.243 ± 0.020** | **0.833 / 0.711** |

Paired: D − E −0.003 ± 0.014, E − D1 +0.032 ± 0.016, D − C +0.051 ± 0.021. The ranking of §2 holds at 8.64 µm
(D and E first, B last); D1 has the second-best AUC. Records: `supplementary/records/pherc1447/`.

**Held out by scroll** (each reading fixed; the selection repeated with each of the 5 scrolls left out and scored on
it; `approach_g`): D 0.379, E + D1 0.372, E 0.366, C 0.361, D1 0.360. Choosing "the best" of 62 combinations on four scrolls and
scoring it on the fifth gives 0.335: every fold picks a different set, so the fixed readings are reported.

**Paired differences:** D − A +0.058 ± 0.024; D − C +0.018 ± 0.021; C − A +0.040 ± 0.019 (C's pre-registered rule);
E − A +0.041 ± 0.018 (E's own evaluation, `ensemble_labels`); G2 − E +0.019 ± 0.009; G1 (the median of 100 views) − E +0.022 ± 0.009; G1 − D +0.009 ± 0.013.
On eight items a paired difference shows only above about 0.02–0.03.

**AUC / AP per item** (the same protocol):

| | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | w02 fine | w02 Diamond |
|---|---|---|---|---|---|---|---|---|
| A | 0.920 / 0.735 | 0.943 / 0.813 | 0.878 / 0.810 | 0.891 / 0.727 | 0.876 / 0.740 | 0.843 / 0.797 | 0.976 / 0.937 | 0.922 / 0.851 |
| B | 0.906 / 0.674 | 0.912 / 0.767 | 0.900 / 0.849 | 0.854 / 0.694 | 0.893 / 0.718 | 0.817 / 0.794 | 0.962 / 0.911 | 0.893 / 0.796 |
| C | 0.933 / 0.726 | 0.926 / 0.768 | 0.887 / 0.836 | 0.900 / 0.772 | 0.889 / 0.747 | 0.787 / 0.754 | 0.979 / 0.943 | 0.920 / 0.843 |
| D | 0.896 / 0.669 | 0.887 / 0.750 | 0.894 / 0.852 | 0.806 / 0.593 | 0.846 / 0.692 | 0.895 / 0.856 | 0.980 / 0.945 | 0.952 / 0.893 |

**The label-free decoy cut** (the depth-reversed reading as decoy; the lowest score at which (decoys + 1) / targets ≤ 1 %),
its true FDR: A 4.7 %, C 3.0 %, D 9.1 %, E 9.4 % (item means; per item 0–21 %, worst on the PHerc0139 items and w02
fine, where the reversed reading does not mimic the real false positives). At the cut C marks 114.4 mm² of ink with
5.6 mm² false (95.4 % precision), A 124.6 mm² with 11.8 mm² false (91.4 %). False ink next to strokes (no-ink pixels
0.1–0.5 mm from labelled ink marked at the FPR-0.5 % threshold): 0.06–0.21 % for every reading above.

## 3. Automatic labels: the rules

Each approach's probability (the mean of its forward views), smoothed by a Gaussian of 0.05 mm: ≥ *green* = almost
certainly ink; ≥ *orange* = very likely ink (shown, never trained on). Its maximum within ± 0.27 mm ≤ *red* = almost
certainly no ink. Only on the sheet's own surface (red needs half of its window on the sheet; cells the extraction filled
over holes are left out).

**At each approach's thresholds, all 8 items** (the protocol of §2; pixels pooled):

| Approach | Thresholds g / o / r | Green found / wrong (real errors) | Orange found / wrong | Red found / wrong |
|---|---|---|---|---|
| A | 0.75 / 0.6 / 0.28 | 30.7 % / 1.44 % (0.52 %), 79.5 mm² | 61.9 % / 10.6 % | 23.2 % / 0.25 %, 233.7 mm² |
| B | 0.743 / 0.6 / 0.307 | 17.0 % / 0.61 % (0.27 %), 43.7 mm² | 51.2 % / 9.0 % | 16.2 % / 0.16 %, 163.8 mm² |
| C | 0.765 / 0.665 / 0.27 | 28.1 % / 1.21 % (0.41 %), 72.6 mm² | 58.3 % / 8.4 % | 16.1 % / 0.02 %, 162.0 mm² |
| D | 0.75 / 0.615 / 0.26 | 32.5 % / 1.26 % (0.32 %), 83.8 mm² | 64.0 % / 10.5 % | 3.0 % / 0.00 %, 30.0 mm² |
| D1 (mean of 20) | 0.785 / 0.625 / 0.245 | 17.8 % / 0.39 % (0.15 %), 45.6 mm² | 62.2 % / 8.09 % | 12.7 % / 0.07 %, 127.6 mm² |
| E (by C's rule) | 0.695 / 0.54 / 0.315 | 41.8 % / 2.07 % (0.39 %) | – | 38.7 % / 0.25 % |

**Per group** (green found / wrong (real); red found / wrong):

| Approach | Six ESRF items | Paris 4 w02 (fine, Diamond) |
|---|---|---|
| A | 16.6 % / 4.41 % (1.27 %); 20.3 % / 0.31 % | 36.2 % / 0.89 % (0.38 %); 25.2 % / 0.21 % |
| B | 7.9 % / 1.14 % (0.14 %); 17.8 % / 0.05 % | 20.6 % / 0.53 % (0.29 %); 15.1 % / 0.25 % |
| C | 15.9 % / 3.60 % (0.80 %); 13.2 % / 0.03 % | 32.9 % / 0.75 % (0.33 %); 18.1 % / 0.01 % |
| D | 13.4 % / 5.17 % (1.21 %); 1.6 % / 0.00 % | 39.8 % / 0.72 % (0.19 %); 4.0 % / 0.00 % |
| D1 | 8.0 % / 2.30 % (1.17 %); 8.0 % / 0.25 % | 21.6 % / 0.10 % (0.00 %); 15.9 % / 0.00 % |

**What the wrong ink marks are** (A at 0.75): on the six ESRF items every marked blob is a real stroke (41 of 41); the
wrong pixels are its fringe (half within 0.05 mm of the labelled stroke, all but 20 pixels within 0.25 mm). On Paris 4
w02 one blob of 126 holds no labelled ink (0.07 mm²).

**How the thresholds were set**:
- **A** (Fragment 6 and the two survey renders, calibrated leaving one item out): among 26 ink rules and 14 no-ink rules,
  the probability smoothed 0.05 mm was the best ink rule, the neighbourhood maximum the only no-ink rule reaching 99 % on
  all three. Green 0.75: precision 0.983 / 0.969 / 1.000; red 0.28 within ± 0.27 mm: negative predictive value
  0.9965 / 1.0000 / 1.0000. A's floor is ~0.25 (label smoothing 0.5): ≤ 0.25 marks nothing.
- **B**: the loosest measured thresholds whose pooled wrong share stays at A's production level.
- **C** (the label study): green and orange the loosest at which C's real errors are no larger a share than A's at
  0.75 / 0.6, on the six ESRF items and on Paris 4; red the loosest at least as pure as A on every item. Held out by
  scroll, green came out 0.765 in four folds of five. At A's thresholds C marks more and dirtier.
- **D**: C's rule on the sentinel's scored pixels against A; leaving one scroll out moves the thresholds by ≤ 0.035. Its
  red stops at 0.26 because on the 1667 region D marks labelled ink as no ink above it.
- **D1**: C's rule against A's recorded production purity (per group); leaving a scroll out: green 0.725–0.815, orange
  0.61–0.64, red 0.24–0.245. At D's thresholds the same reading finds 37.7 % green at 1.24 % wrong (0.43 % real) and
  27.1 % red at 0.26 % wrong.
- **E**: A's rule structure on the mean of A–D at the round thresholds 0.70 / 0.60 / 0.30 (the leave-one-scroll-out
  choices: green 0.66–0.72, orange 0.55–0.60, red 0.30–0.33). At those thresholds, on its own re-rendered pixels: green
  40.6 % at 98.1 % correct (A 30.8 %, 98.5 %), red 31.6 % at 99.86 % (A 23.6 %, 99.67 %); per scroll A's purity holds
  except PHerc1667's green (87.4 % against A's 91.2 %).

**Held-out ranking of the label rules** (73 approaches of 11 stored models × 4 readings, rule and threshold chosen
leaving one scroll out; the study that kept A's labels in production before D, D1 and E existed): no average of three or
four models held its label purity on every held-out scroll (0 of 14); PHerc0814 decides the no-ink side.

## 4. Test-time views

The same 20 forward views for A–D (the 8 symmetries; in-plane ×0.8 / 0.9 / 1.15 / 1.3; depth ×1.25 with in-plane ×0.8;
depth ×0.85 / ×1.15; the window moved −2 / −1 / +1 / +2 layers; blur 0.8 px):

| | A | B | C | D |
|---|---|---|---|---|
| ink found, production reading | 0.323 | 0.284 | 0.362 | **0.380** |
| ink found, mean of the 20 | **0.349** (+0.026 ± 0.011) | 0.294 (+0.010 ± 0.009) | 0.348 (−0.014 ± 0.011) | 0.355 (−0.024 ± 0.014) |
| best single view | rot 90 0.318 | transpose 0.275 | mirror y 0.343 | window −2 layers 0.356 |
| green of the mean of 20 at the production's purity | **37.2 %** at 0.715 (production 29.7 %) | **21.9 %** at 0.715 (15.3 %) | 26.1 % at 0.76 (27.2 %) | 29.4 % at 0.755 (32.2 %) |
| green where ≥ 15 of 20 views agree: found / wrong (real) | 24.3 % / 0.46 % (0.04 %) | 11.6 % / 0.11 % (0.00 %) | 22.7 % / 0.51 % (0.03 %) | 31.8 % / 1.15 % (0.31 %) |

A and B gain from averaging views; C and D do not (their selected 2–3 views are better). The pipeline's 20-view grid
(`ink-iter tta`: AM, AU, BU, CU, DU) and its numbers: [`fine_tuning/README.md`](fine_tuning/README.md) §2.

**D1** was trained on the variations these views make, and gains from them: mean of 20 0.361 against D's 3 views
0.350 on the same model. More views do not help it further: 8 symmetries 0.357, the 36 of `d1_eval` 0.351, 56 views
(`tta_more`: random subsets of every size, 60 per size) and 207 views on crops (`tta_wide`) leave the mean of 20 the best
fixed reading; unions, medians, trimmed means and learned per-pixel combinations of D1's views do not survive a held-out
scroll. Single views (point estimates): transpose 0.344, mirror y 0.341, in-plane ×1.3 0.340, plain 0.321, window
2 layers deeper 0.248.

## 5. Combinations and the recommended readings

Every mean of 1–5 members from the production readings (A, B, C, D, D1) and from the 20-view readings (A20, B20, C20,
D20, D1), plus medians, unions and veto rules (`approach_g`), at A's purity bar per group. **The rule: the cheapest
reading within noise of the best**, cost counted in inference passes.

**Detection** (paired against D's production):

| Reading | Passes | Ink found | Against D |
|---|---|---|---|
| C20 + D20 + D1 | 60 | 0.391 | +0.012 ± 0.016 |
| median of A's and D's 40 views | 40 | 0.390 | +0.011 ± 0.010 |
| median of 100 views (A–D, D1 × 20; G1) | 100 | 0.388 | +0.009 ± 0.013 |
| A20 + C20 + D20 + D1 | 80 | 0.386 | +0.008 ± 0.013 |
| A20 + D20 (G2) | 40 | 0.385 | +0.006 ± 0.011 |
| C + D + D1 | 25 | 0.384 | +0.005 ± 0.016 |
| **D's production** | **3** | **0.379** | – |
| E + D1 | 29 | 0.372 | −0.007 ± 0.015 |
| E (A + B + C + D) | 9 | 0.366 | −0.013 ± 0.014 |
| D1, mean of 20 | 20 | 0.360 | −0.018 ± 0.022 |
| any weight average of D and D1 (25 / 50 / 75 % D1) | 3–20 | 0.30–0.32 | −0.06 to −0.08 |

(`approach_g` scores every reading again from the stored maps; its D, C and D1 come out within 0.001 of §2.)
Everything from E to C20 + D20 + D1 is within noise of each other; the 40–100-pass ensembles beat E (2.2–2.4 paired SE)
but not D. A weight average of D and D1 fails: two separately trained networks do not share one basin; combine them by
averaging predictions.

**Labels** (thresholds by C's rule against A's recorded purity; "held out" = thresholds chosen leaving each scroll out):

| Reading | Passes | Thresholds g / o / r | Green: found / real errors | Held out | Red: found / wrong | Held out |
|---|---|---|---|---|---|---|
| A's production (the bar) | 2 | 0.75 / 0.6 / 0.28 | 30.7 % / 0.52 % | – | 23.2 % / 0.25 % | – |
| D's production | 3 | 0.75 / 0.615 / 0.26 | 32.5 % / 0.32 % | 32.8 % | 2.9 % / 0.00 % | 3.3 % |
| **E's mean** | **9** | 0.695 / 0.54 / 0.315 | **41.8 % / 0.39 %** | **46.2 %** | 38.7 % / 0.25 % | 35.5 % |
| **median of A–D production** | **9** | 0.71 / – / 0.31 | 41.3 % / 0.38 % | – | **40.3 % / 0.19 %** | (39.4 %) ¹ |
| E + D1 | 29 | 0.695 / 0.535 / 0.305 | 43.0 % / 0.37 % | 47.2 % | 36.9 % / 0.22 % | 34.7 % |
| median of the 5 production readings | 29 | 0.71 / – / – | 43.5 % / 0.41 % | – | 38.7 % / 0.18 % | – |
| A20 + D20 (G2) | 40 | 0.685 / 0.54 / 0.295 | 47.3 % / 0.45 % | 47.3 % | 36.6 % / 0.21 % | 36.6 % |
| median of 100 views (G1) | 100 | 0.70 / – / 0.29 | 47.0 % / 0.49 % | (48.2 %) ¹ | 40.0 % / 0.19 % | (39.7 %) ¹ |
| D1: every one of its 8 symmetry views | 8 | 0.75 / – / 0.29 | 30.9 % / 0.3 % | 31.6 % | 26.6 % / 0.2 % ² | 27.7 % |
| D1: every one of its 36 views | 36 | 0.67 / – / – | 36.2 % / 0.3 % | 36.9 % | 21.9 % / 0.1 % ² | 22.7 % |
| D1: mean of 20 | 20 | 0.785 / 0.625 / 0.245 | 17.8 % / 0.15 % | 19.6 % | 12.7 % / 0.07 % | 12.7 % |
| F: green where ≥ 3 / ≥ 2 of A–E agree | 9 | each its own | 29.9 % / 0.11 %; 36.5 % / 0.29 % | – | – | – |

¹ The held-out figure of the whole rule search (the rule re-chosen per fold), not this rule fixed. ² Red where no view
says ink (the maximum over the views). No bootstrap SE was computed for the labels; in-sample and held-out figures
differ by 1–5 points, so differences under about 4–5 points are ties. The union of all views does not work (to stay as
pure as A its threshold rises to 0.78–0.82 and it finds 5–25 %); the best point is the middle of the family (a median).

**The recommendation:** detection = D's production (3 passes); green = E's mean ≥ 0.695; red = the median of A–D ≤ 0.31.
All three come from the 9 passes E already runs. With D1 alone: its 8-symmetry consensus. If labels must be maximised
regardless of cost, A20 + D20 (40 passes) gives the most consistent green. A fine-tuned model shifts its probability
scale, so the thresholds must be re-chosen after a fine-tune.

## 6. How each model was chosen

**A** (the one-standard-error rule over 276 model × view pipelines; every pipeline from 2 to 6 passes within noise):

| Passes | Best pipeline at that cost | Ink found | Best − this | True FDR at nominal 1 % |
|---|---|---|---|---|
| 1 | 256 px checkpoint 35k, plain | 0.306 ± 0.029 | +0.032 ± 0.021 | 4.6 % |
| **2** | **256 px checkpoint 35k, plain + 180° (A)** | **0.323 ± 0.029** | **+0.016 ± 0.017** | **4.7 %** |
| 3 | 256 px greedy average, plain + ×0.7 + 180° | 0.336 ± 0.029 | +0.003 ± 0.011 | 5.3 % |
| 4 | 256 px greedy average, 4-pass | 0.333 ± 0.030 | +0.006 ± 0.013 | 7.7 % |
| 6 | 256 px average 20k–40k + 128 px checkpoint 35k, plain + ×0.7 + 180° (best) | 0.339 ± 0.031 | 0 | 8.3 % |

The 256-px window beat 128 px (phase 1: 0.374 vs 0.347 on PHerc0500P2's coarse render; phase 2: best 128-px model 0.288,
256-px 0.333). **B** is the 128-px run's best single checkpoint (35k: 0.279 ± 0.029 with the 4-pass; 40k–60k 0.25–0.27).

**C** (the rule fixed before scoring, paired, mean of 8):

| Comparison | C side | A side | Difference |
|---|---|---|---|
| **Rule: C's pick vs A's production pipeline** | 0.363 | 0.323 | **+0.040 ± 0.019 (2.1 SE)** |
| Both read plain + 180° | 0.354 | 0.323 | +0.031 ± 0.018 |
| Best 1-view of each | 0.345 | 0.318 | +0.027 ± 0.019 |
| Plain vs plain | 0.328 | 0.306 | +0.022 ± 0.018 |
| Best 2-view of each (the strictest) | 0.363 | 0.343 | +0.020 ± 0.017 |

**D** (4-pass; A's score at the same step in brackets, unpaired): checkpoints 5k 0.311 (0.218), 10k 0.280 (0.255), 15k
0.271 (0.273), 20k 0.295 (0.309), 25k 0.302 (0.298), 30k 0.263 (0.313), 35k 0.284 (0.320), 40k 0.297 (0.310); planned
averages 15k–40k 0.321, 20k–40k 0.322 (A's 0.318, 0.323); **greedy 5k + 20k + 25k 0.356 ± 0.031**, then its 3-view
reading 0.381 (the 4-pass's in-plane ×0.7 dropped).

**D1** (`d1_eval`, D's reading on every candidate, then views):

| Model | Ink found | vs the pick |
|---|---|---|
| checkpoints 5k / 10k / 15k | 0.294 / 0.257 / 0.301 | −0.056 / −0.093 / −0.049 |
| checkpoints 20k / 25k | 0.340 / 0.338 | −0.010 / −0.011 (± 0.010) |
| average 10k–25k / 15k–25k | 0.339 / 0.349 | −0.011 / −0.001 |
| **average 20k–25k** | **0.350 ± 0.030** | – |
| greedy average 5k + 20k + 25k | 0.312 | −0.038 ± 0.021 (5k's weights too far from 20k / 25k to average) |
| prediction ensemble 20k + 25k (reported only) | 0.354 | +0.004 ± 0.007 |

Readings of the 20k–25k average (36 views): the search's pick, transpose + 180°, 0.380 ± 0.026 in-sample, **0.300 held
out**; the mean of tta20's 20 views 0.361 (held out 0.361); D's reading 0.350; plain 0.321; all 36 views 0.351. Best
fixed reading on every held-out scroll (mean of 20 / D's reading): Fragment 6 0.282 / 0.269, PHerc0139 0.246 / 0.239,
PHerc0814 0.363 / 0.357, PHerc1667 0.221 / 0.198, Paris 4 0.582 / 0.570. D1 gains from averaging views (+0.011 over D's
reading on the same model); D did not (its mean of 20 −0.024 below its own 3 views). Moving the depth window is D1's
worst single view (2 layers deeper: 0.248); for D those moves were the best.

## 7. Why D1: what the stored models miss, and D1 on PHerc0211

**What the stored models are not invariant to** (inference only, mean AUC over seven labelled held-out parts of
PHerc0139, 0814, 1667 and Paris 4; `contact_flatten_aug`): an augmentation teaches something only where the models drop.

| Augmented input (labels unchanged) | A | C | D | Verdict |
|---|---|---|---|---|
| none | 0.906 | 0.908 | 0.904 | |
| contact: a real sheet laid on the written face (the training draw) | 0.760 | 0.747 | 0.724 | the main gap |
| contact: the part's own next winding moved in, no air left (the reference) | 0.776 | 0.790 | 0.783 | the draw matches reality |
| voxel size: content 0.8× in 3-D | 0.844 | 0.868 | 0.847 | the second gap |
| over-retrieved phase low-pass, b 4 | 0.835 | 0.856 | 0.843 | a gap |
| oblique sampling 25° + wander | 0.881 | 0.888 | 0.895 | small |
| flatten distortions (training draw) | 0.893 | 0.897 | 0.895 | small: insurance |
| voxel size 1.25× | 0.890 | 0.893 | 0.895 | small |
| ink's contrast reversed, papyrus structure kept | 0.906 | 0.895 | 0.891 | none: insurance |
| worst common stack (ink removed, contact, low-pass) | 0.716 | 0.709 | 0.718 | the evidence survives stacking |

The packing the training draw produces matches the reference (the part's own next winding moved in, no air left):
front fill p50 0.57 against 0.59, contact share 13 % against 12 % (the training items as they are: front fill 0.33;
`contact_flatten_aug/results/items_calibration_h7.txt`).

**D1 on PHerc0211** (§11). As stored, D1's reading of the held-out sheet QX58 stands above its
depth-reversed control as A's does: the label-free cut (the threshold at which the reversed reading estimates 1 % false
ink) leaves 1.0 % of the sheet above it for D1 and A, 0.37 % for B, 0.26 % for C, 0.02 % for D, 2.7 % for E; D1's top
1 % agrees with E's at 0.56 (D 0.54). Fine-tuned on the same labels as D, B and A (iteration 1), its share above 0.5
rises from 11.6 % to 19.3 % (D 12.2 → 19.7 %) and its cut falls to 0.17 % (D 0.04 %, A 0 %, E 1.3 %); its own label
thresholds, set on the stored model, no longer apply after the fine-tune. Whether D1 reads packed papyrus better than D
is not measured on labelled data here.

## 8. Training curves

The trainer's online validation (Paris 4 w02 fine, held out; balanced accuracy / unsmoothed BCE at threshold 0.5; a
monitor, not the selection):

| Step | A (256 px) | B (128 px) | C (pretrained) | D | D1 |
|---|---|---|---|---|---|
| 5k | 0.760 / 0.497 | 0.594 / 0.616 | 0.827 / 0.462 | 0.863 / 0.352 | 0.834 / 0.370 |
| 10k | 0.859 / 0.426 | 0.732 / 0.547 | 0.867 / 0.399 | 0.889 / 0.361 | 0.894 / 0.382 |
| 15k | 0.852 / 0.406 | 0.719 / 0.519 | 0.877 / 0.379 | 0.912 / 0.350 | 0.901 / 0.364 |
| 20k | 0.887 / 0.392 | 0.802 / 0.471 | 0.888 / 0.369 | 0.898 / 0.357 | 0.908 / 0.364 |
| 25k | 0.892 / 0.380 | 0.835 / 0.456 | 0.886 / 0.370 | 0.912 / 0.350 | 0.901 / 0.341 |
| 30k | 0.880 / 0.383 | 0.816 / 0.470 | 0.898 / 0.363 | 0.913 / 0.356 | – |
| 35k | 0.897 / 0.372 | 0.862 / 0.425 | – | 0.900 / 0.343 | – |
| 40k | 0.886 / 0.371 | 0.848 / 0.421 | – | 0.910 / 0.344 | – |
| 60k | – | 0.864 / 0.401 | – | – | – |

C's BCE is below A's at every step (its pretraining's head start: +0.067 balanced accuracy at 5k). C's pretraining loss:
0.654 at 2.5k, 0.527 at 5k, 0.489 at 10k, 0.474 at 15k, 0.473 at 17.5k (flat), then 0.472 → 0.450 over the cool-down
(`models/pretrained/C_pt1_masked_reconstruction/records/`).

## 9. Other findings that shaped the pipeline

| Topic | Finding | Consequence |
|---|---|---|
| Render input | most of what the models read around the surface is scan data outside the sheet's own voxels | every sheet rendered from the scan along the mesh, 33 layers, nothing masked |
| Depth window | shifting the 17-layer window ±4–6 layers is clearly worse; ±1–2 layers change AUC / AP by < 0.5 point | the standard window, centred on the mesh |
| Depth search | all four approaches read at 17 depths (−118 … +118 µm): depth 0 is the best or within noise (only A gains +0.031 ± 0.019 at +30 µm); an auto-depth rule loses 0.18–0.22 of ink found and makes ~25 % of green marks wrong | meshes as traced; auto depth only as a visual aid |
| Mesh holes | hole shapes placed on the labelled items: ink found −18 % (median), green recall −26 % within ~0.3 mm of a hole | holes cost ink near them |
| Views | on official 128-px models the 4-pass reading raised ink found from 19.5 to 26.7 %; for the all1 models two views capture most of the gain | 2–3 views per approach; D1 20 |
| Fine-tuning on few labels | green grows on held-out sheets, but on some sheets the depth-reversed reading grows with it | iterations judged by the decoy and blind reading, not by green area |
| A fine-tuned on E's automatic labels (Fragment 6, unseen) | at equal purity worse (green 19 % at 90 % correct vs A's 36 %; ink found −0.088 ± 0.057); at A's thresholds its green grows 4.7× at 85 % correct | a fine-tune on automatic labels shifts the probability scale up; ink labels come from strokes read by a person |
| Fine-tune recipe | the from-scratch recipe (batch 64, no EMA) on a few marks turned most of a held-out sheet into ink; so did ink-only labels | 1/5 of the peak rate, batch 16, EMA, automatic no ink at 3 × the ink, drawn pixels weigh 4 |
| EMA start | the official trainer's weight average began at the random initialisation when loading a weights-only checkpoint | fixed to start from the checkpoint (`ink9um_job.start_from_checkpoint`) |
| DinoVol (`final_model`) | 0.151 on 3 items (0139 survey 0.025) though trained on their fine labels | removed |
| Line gaps | on the unrolled-scroll banner image: line pitch 5.66 mm, letter band 2.18 mm; the middle third of a gap holds 4.5–5.8 % ink | red between rows is mostly right |
| Ensembles for labels | a learned linear combiner of A–D matches the mean; a learned convolutional combiner fits its training scrolls and fails held out | E = the plain mean |
| C and D cool-downs | C resumed 30k → 33k and D 40k → 43k with the learning rate cooled to 0 | neither selected; kept in `checkpoints/` |

"Fine-tuning on few labels" was measured on unread scrolls' sheets rendered while the normals were still oriented
cell by cell (toward a scroll axis); where that flipped part of a sheet, its depth-reversed reading mixed the two
orders. Every render in this release takes one orientation per sheet ([`code/ink_detection_iteration/docs/METHOD.md`](code/ink_detection_iteration/docs/METHOD.md)).

## 10. Limits

- **A small test set:** 8 items, ~9 cm², five scrolls, two groups. A paired detection difference shows only above about
  0.02–0.03; label differences under ~4–5 points are ties.
- **Selection optimism:** every checkpoint, average, reading and threshold was chosen on these items, so the absolute
  numbers are optimistic; the held-out-by-scroll figures estimate by how much (D1's search pick: 0.380 in-sample, 0.300
  held out; the fixed readings move by ≤ 0.002).
- **Format:** only two small items (31 mm², 9.3 mm² of ink) are in the prize scans' format (9.362 µm survey renders);
  at 8.64 µm, PHerc1447's two labelled windings (§2), measured after every choice was made.
- **Density:** the items are text-dense; on prize sheets with little ink the automatic labels are less pure.
- **Fine-tuned models** are not scored on public ground truth; their thresholds were set on the stored models.
- **Labels are hand-traced:** they miss faint ink (negative predictive values are upper bounds) and their edges cap
  pixel precision at ~97–98 %.
- **One seed per model:** two seeds of the official recipe differ by up to 0.065 AUC on scroll surfaces.

<!-- COMPARISON: start. This section, README.md's "Comparison" and the folder supplementary/comparison/ hold everything
measured on other models; removing the three leaves the release complete (the numbered sections stay 1-12). -->

## Comparison: the official 9 µm model, Reader V3 and the First Letters sheets

**The models compared**, each read by the same engine (`ink9um_infer.py`, the official inference recipe), forward:

| Model | What | Trained on | Reading |
|---|---|---|---|
| official [`scrollprize/ink_9um`](https://huggingface.co/scrollprize/ink_9um) | `hybrid_3d2d`, seeds 42 and 43, checkpoints 10k–75k (revision `7109667e`, unchanged since 2026-08-14) | the official corpus only: 29 representations of PHerc0139, 1667, Paris 4, 0814 (119.0 cm² supervised) | seed 43's early average (the uniform weight average of steps 10k, 20k, 30k) through `all1_refit`'s 4-pass (plain, in-plane ×0.7, depth ×1.25 with in-plane ×0.8, 180°; the mean of the views' ranks): the reading of its recorded 0.231 |
| [Reader V3](https://github.com/DomRusso2/reader-v3) (Domenico Russo, MIT) | `domenicor046/reader-v3` @ `aee1d64b` (`reader-v3.pth`, sha256 `ea405417…`): Reader v2 continued on 256-px, then 384-px windows | the official corpus plus dense labels from 2.4 µm maps of 70 segments of PHerc0139, 0814, 0500P2, 0009B, 0343P, 0172 ([reader-v2-labels](https://huggingface.co/datasets/domenicor046/reader-v2-labels)) | plain, 384-px windows |
| A, B, C, D, D1, E | §2 | all1 (§1) | their production readings (§2) |

The scores follow the sentinel's protocol (§1: ink found at FPR 0.5 % per item, the 1 mm block bootstrap with fixed
draws, so differences are paired). **The maps reproduce the records:** on the 8 items A 0.323, B 0.284, C 0.362,
D 0.380 (0.3795), D1 0.361, E 0.366, AUC / AP to the third decimal; the official seed 43 early average 0.233 on the six
ESRF items from forward maps only (recorded 0.231: its 4-pass also pooled the depth-reversed ranks).

### PHerc1447 (8.64 µm): the cleanest test

None of the eight readings trained on any of PHerc1447; Reader V3's page names PHerc1447 w058 as never seen. The data
and protocol of §2 (C's label-free pretraining saw PHerc1447's CT, no labels).

| Reading | w058: ink found / AUC / AP | w060: ink found / AUC / AP | **Mean (2)** | vs official | vs Reader V3 |
|---|---|---|---|---|---|
| A | 0.249 / 0.837 / 0.709 | 0.137 / 0.721 / 0.576 | 0.193 ± 0.020 | +0.071 ± 0.018 | +0.001 ± 0.019 |
| B | 0.214 / 0.834 / 0.703 | 0.125 / 0.750 / 0.568 | 0.169 ± 0.017 | +0.047 ± 0.017 | −0.023 ± 0.017 |
| C | 0.247 / 0.863 / 0.741 | 0.130 / 0.758 / 0.605 | 0.189 ± 0.022 | +0.067 ± 0.021 | −0.004 ± 0.022 |
| D | **0.314** / 0.842 / 0.740 | 0.166 / 0.745 / 0.606 | 0.240 ± 0.018 | +0.118 ± 0.017 | +0.048 ± 0.019 |
| D1 | 0.259 / 0.856 / 0.739 | 0.163 / 0.781 / **0.646** | 0.211 ± 0.020 | +0.089 ± 0.020 | +0.019 ± 0.020 |
| E (A–D mean) | 0.301 / **0.883 / 0.777** | **0.185 / 0.784** / 0.644 | **0.243 ± 0.020** | **+0.121 ± 0.017** | **+0.050 ± 0.016** |
| official `ink_9um` seed 43, average 10k–30k | 0.201 / 0.760 / 0.623 | 0.043 / 0.659 / 0.442 | 0.122 ± 0.015 | – | −0.070 ± 0.019 |
| Reader V3 | 0.225 / 0.851 / 0.724 | 0.160 / 0.768 / 0.618 | 0.192 ± 0.020 | +0.070 ± 0.019 | – |

**Depth order:** the dataset stores the layers in the order its own models read reversed; a probe chose it before any
score (Reader V3 on w058: AUC 0.475 as stored, 0.851 reversed), and every model read the same reversed stack.
Figures: [`supplementary/comparison/figures/`](supplementary/comparison/README.md) (`pherc1447_*`).

### The held-out items

Per item (the protocol of §2; A–E and D1 are §2's rows); Paris 4 w02 is in the training of the official model and Reader V3,
so the **six ESRF items** are the fair comparison (Reader V3 trained on other segments of PHerc0139 and PHerc0814,
not these):

| | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | **Six ESRF items** | w02 fine ¹ | w02 Diamond ¹ |
|---|---|---|---|---|---|---|---|---|---|
| official `ink_9um` seed 42, average 10k–30k (recorded) | 0.098 | 0.108 | 0.377 | 0.203 | 0.138 | 0.339 | 0.210 | – | – |
| official `ink_9um` seed 43, average 10k–30k (recorded) | 0.130 | 0.138 | 0.390 | 0.232 | 0.141 | 0.357 | 0.231 | – | – |
| the same, forward maps only (measured here) | 0.134 | 0.138 | 0.388 | 0.235 | 0.138 | 0.368 | 0.233 ± 0.037 | 0.538 | 0.052 |
| Reader V3 | 0.114 | 0.202 | 0.048 | 0.234 | 0.167 | 0.358 | 0.187 ± 0.039 | 0.738 | 0.289 |
| A | 0.364 | 0.218 | 0.223 | 0.169 | 0.249 | 0.318 | 0.257 ± 0.039 | 0.596 | 0.444 |
| C | 0.320 | 0.210 | 0.367 | 0.278 | 0.310 | 0.398 | 0.314 ± 0.040 | 0.613 | 0.399 |
| D | 0.264 | 0.312 | 0.451 | 0.175 | 0.267 | 0.432 | **0.317 ± 0.044** | 0.628 | 0.507 |
| D1 | 0.282 | 0.302 | 0.394 | 0.221 | 0.191 | 0.333 | 0.287 ± 0.040 | 0.652 | 0.513 |
| E | 0.354 | 0.253 | 0.399 | 0.174 | 0.231 | 0.423 | 0.306 ± 0.040 | 0.637 | 0.459 |

¹ Trained on by the official model and by Reader V3: not a comparison.

AUC / AP on the six ESRF items: official 0.844 / 0.693, Reader V3 0.886 / 0.725; A 0.892 / 0.770, B 0.880 / 0.750,
C 0.887 / 0.767, D 0.871 / 0.735, D1 0.896 / 0.771, E 0.906 / 0.791. Paired on the six: D − official +0.083 ± 0.029,
C − official +0.080 ± 0.026, E − official +0.073 ± 0.021, D1 − official +0.053 ± 0.028, A − official +0.023 ± 0.026,
B − official +0.001 ± 0.026; D − Reader V3 +0.130 ± 0.039, E − Reader V3 +0.119 ± 0.034. Reader V3's lowest item is
the 0814 region (0.048, with AUC 0.941: its strongest false marks outrank most ink there).

**The official final checkpoints (step 75k), AUC / AP** (the evaluation of the first retrain r1, slices as stored, whole
Fragment 6 and the official validation regions pooled; another protocol than the tables above):

| | Fragment 6 | Official regions (pooled) | AP: 0139 / 0814 / 1667 region |
|---|---|---|---|
| official seed 42, step 75k | 0.746 / 0.357 | 0.849 / 0.743 | 0.622 / 0.839 / 0.735 |
| official seed 43, step 75k | 0.768 / 0.442 | 0.913 / 0.808 | 0.817 / 0.784 / 0.829 |
| r1 (the official recipe on official corpus + 0841, 0009B, 0500P2, Fragments 1–5), step 100k | 0.918 / 0.714 | 0.911 / 0.794 | 0.722 / 0.808 / 0.830 |
| A / C / D (the protocol of §2) | 0.920 / 0.735; 0.933 / 0.726; 0.896 / 0.669 | – | 0.813 / 0.810 / 0.727; 0.768 / 0.836 / 0.772; 0.750 / 0.852 / 0.593 |

On the official regions (unseen parts of segments both trained on) the all1 recipe is on par with the official seeds; on
Fragment 6 and on the survey renders, the formats the official corpus lacks, it is far ahead (most of Fragment 6's lead
comes from Fragments 1–5 in training). **Automatic labels:** the official seeds, alone or averaged, mark under 0.1 % of
the ink at 98 % precision on the six items.

### PHerc0211 QX58

The held-out sheet of §11 (never labelled, never trained on), read by the official model and Reader V3 in both depth
orders on the same render as §11 (one normal orientation per sheet, 3848 × 3280 px), beside D1 and E at iteration 0
(as stored): figure `cmp_qx58.png`. No ground truth: the image against the depth-reversed control is the judgement
(§11).

### The First Letters sheets

The meshes supplied with five First Letters prize-winning submissions (sources linked in README.md, "Comparison"), each as published,
rendered from the open CT by the pipeline (`custom_sample.py`, `ink-iter render`: 33 layers at the scan's pitch) and
read by A, B, C, D, D1, the official early average and Reader V3 (E = the mean of A–D), forward. No model trained on
them; C's label-free pretraining included the five scrolls' CT (the same scans), without labels. No ground truth: each
sheet is shown beside the submitted image.

**Renders.** No scroll axis is published for these scrolls; the volume's centre stands in for it. The render takes one
normal orientation for the whole sheet, the side most of its cells face toward that axis, so the rough axis only picks
the recto. PHerc. 306B's rows are flipped (its claim image is the render flipped top to bottom); PHerc. 343 is shown
turned 180°, to the submission's reading orientation. The others are shown as rendered, which matches their submitted images.

| Sheet | Pitch | Render (px) | Area | Cells facing the axis | Recto from the front | Reader V3, 99th pct forward / reversed | Share ≥ 0.5 forward / reversed |
|---|---|---|---|---|---|---|---|
| PHerc. 343 | 8.64 µm | 2541 × 6701 | 809.0 mm² | 0.909 | 0.898 | 0.796 / 0.507 | 11.6 % / 1.1 % |
| PHerc. 306B | 8.64 µm | 4881 × 7761 | 2203.2 mm² | 0.957 | 0.952 | 0.731 / 0.576 | 4.3 % / 2.3 % |
| PHerc. 211 | 9.362 µm | 601 × 6041 | 251.7 mm² | 1.000 | 0.998 | 0.771 / 0.694 | 11.4 % / 7.3 % |
| PHerc. 846A | 9.362 µm | 2081 × 5841 | 924.6 mm² | 0.854 | 0.851 | 0.740 / 0.614 | 8.5 % / 3.0 % |
| PHerc. 846B | 9.362 µm | 6301 × 6301 | 1947.0 mm² | 0.788 | 0.787 | 0.783 / 0.530 | 9.5 % / 1.3 % |

The depth order checks out on every sheet: Reader V3's forward reading is the stronger. Where a sheet's cells face the
axis both ways (PHerc. 846B: 21 %), orienting each cell on its own would reverse the depth order there. On 343 and
846B, read earlier that way on the same pixel grid, the earlier forward maps and these agree where the two rules agree
(D: r 0.995 / 0.999) and not where the per-cell rule flipped (r 0.10 / 0.81, high-pass 0.20 / 0.16); there Reader V3's
earlier forward map matches its reversed map here (r 0.95, high-pass 0.86).

**Figures** (`supplementary/comparison/figures/`): `fl_overview.png`, each submitted image beside D1, E, the official
model and Reader V3; `fl_<sheet>.png`, each sheet's submitted image (credited) above the CT and every model; the
alternate style (each map in cyan over the dimmed CT): `alternates/fl_<sheet>_overlay_cyan.png`.

### Records

| Numbers | Record |
|---|---|
| PHerc1447, the items (official, Reader V3), the paired differences | `supplementary/comparison/records/scores.json` (`score_compare.py`, from the maps of the comparison's run) |
| The comparison's runs (models, views, checkpoints, timings) | `supplementary/comparison/records/runs.json` |
| The First Letters renders (sources, mesh checksums, normal orientation, the depth-order check) | `supplementary/comparison/records/fl_renders.json` |
| Official early averages (recorded) | `code/ink_detection/ink9um_train/experiments/all1_refit/results/sentinel/all1/sentinel.md` (rows `official_soup42_early`, `official_soup43_early`) |
| Official at 75k, r1 | `supplementary/records/official_ink_9um/` (`eval_fragment6_official.json`, `eval_official_validation.json`, `eval_fragment6.json`), made by `ink9um evaluate` (`code/ink_detection/ink9um_train/`) |

<!-- COMPARISON: end -->

## 11. PHerc0211: iterations 0 and 1

Iteration 0 (every approach as stored) and iteration 1 (D, B, A and D1 fine-tuned on site1s2 alone, on the same
labels) on the held-out sheet QX58 and on the training sheet site1s2, rendered with one normal orientation per sheet,
with every number: [`pherc0211/README.md`](pherc0211/README.md). In short, on QX58: certain ink (mm²) at iteration 0
A 13.66, B 8.60, C 11.91, D 14.00, E 15.55, D1 6.07 (20 views); at iteration 1 A@it1 39.17, B@it1 25.54, D@it1 35.64,
E 29.48, D1@it1 2.43 (its thresholds, set on the stored model, no longer apply); the share above 0.5 rises with it
(A 10.5 → 20.7 %, D1 11.6 → 19.3 %), so the judgement is the image against iteration 0 and the depth-reversed control,
not the area.

## 12. Where each number comes from

| Numbers | Record (in this repository) |
|---|---|
| §1–2: A–D, their 20 views | `code/ink_detection/ink9um_train/experiments/tta20/results/` (`tta20.md`, `<X>_scores.json`) |
| §2: D1 | `models/D1_ink9um_all1-r3d50-geom/records/selection/` (`search.json`, `models.json`), `reports/d1_eval.md` |
| §2, §5: E, combinations, medians, held out by scroll | `code/ink_detection/ink9um_train/experiments/approach_g/results/` (`g.json`, `union_veto.json`, `med_detect.json`, `gsoups.json`) |
| §2: PHerc1447 | `supplementary/records/pherc1447/` (`scores.json`, `README.md`) |
| §2: the decoy cut, the models' own evaluations | `models/*/records/heldout_scores.json`, `models/*/reports/` |
| §3: label rules | `tta20/results/`, `d1_eval/results/`, `ensemble_labels/results/`, `approach_g/results/g.json`; A's rule study, C's held-out folds, the wrong marks' blobs and the held-out ranking of the label rules: `code/ink_detection_iteration/docs/METRICS.md` §5 |
| §4: views | `tta20/`, `d1_eval/`, `tta_more/`, `tta_wide/` |
| §6: selection | `models/A_ink9um_all1-w256/reports/pipelines.*`, `models/C_ink9um_all1-w256-pt1/reports/`, `models/D_ink9um_all1-r3d50/reports/` (`sentinel.*`, `approach_d.*`), `experiments/d1_eval/`; the window choice: `experiments/prod1_w256/records/`, `experiments/all1_refit/results/` |
| §7: D1's augmentation | `experiments/contact_flatten_aug/results/` |
| §11: PHerc0211 | `pherc0211/iteration_0/`, `pherc0211/iteration_1/` |
| §8: training | `models/*/records/validation_metrics.jsonl`; `models/pretrained/C_pt1_masked_reconstruction/records/` |
| §9 | depth search, A fine-tuned on E's labels, label ensembles: `experiments/depth_search/results/`, `finetune_on_e/results/`, `ensemble_labels/results/`; the other rows: `code/ink_detection_iteration/docs/METRICS.md` §6 |

Experiment paths are under `code/ink_detection/ink9um_train/experiments/`; each experiment's results folder holds its
scores as written by its scripts, its `README.md` the study as run.
