# Which reading to use: ink detection, sure ink (green), sure no ink (red)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Status:** the decision from every reading measured on the eight sentinel items, as of 2026-11-13. It covers:
- `tta20` (A-D through 20 views);
- `d1_eval` (D1's checkpoints and views);
- `approach_g` (combinations of A-D and D1, D ⊕ D1 averages, unions and medians);
- `tta_more` (56 views of D1);
- `tta_wide` (207 views of D1 on crops).

The rule: **the cheapest reading within noise of the best.** Cost is counted in inference passes (one pass = one
model read through one view).

## The answer

| Output | Use | Passes | Result | Best measured, and why it is not chosen |
|---|---|---|---|---|
| **Ink detection** (the probability map) | **D's production reading**: the mean of D's views plain, depth ×1.25 / in-plane ×0.8, and 180° | **3** | ink found at FPR 0.5 % **0.379** (held out by scroll: 0.379) | C20 + D20 + D1, 60 passes, 0.391: +0.012 ± 0.016 over D, within noise. Every reading above D is within 1.1 paired SE of it. |
| **Green: sure ink** | **E's mean** (A, B, C, D production, averaged) smoothed 0.05 mm **≥ 0.695** | **9** | **41.8 %** of the ink, 0.39 % real errors (A: 30.7 %, 0.52 %); thresholds chosen held out: 46.2 % | A20 + D20, 40 passes: 47.3 % (held out 47.3 %). +5.5 points in-sample but +1.1 held out, so probably a tie (see Noise). |
| **Red: sure no ink** | **The median of A-D's production readings** (the mean of the middle two), its maximum within ± 0.27 mm **≤ 0.31** | **9** (the same as green) | **40.3 %** of the no ink, 0.19 % wrong (A: 23.2 %, 0.25 %) | The median of 100 views (five models × 20), 100 passes: 40.0 %. A tie at 11× the cost. |

**All three come from one inference, the 9 passes E already runs** (A, B, C, D at their production views). Nothing
beyond the delivered inference is needed.
- D's map is the detection image.
- E's mean gives green.
- A-D's median gives red.

**Only D1 (one model):** use consensus across its views (`tta_more`).
- **Green:** where every one of the 8 symmetries is ≥ 0.75. That is 30.9 % (held out 31.6 %) at 8 passes. With
  d1_eval's 36 views ≥ 0.67 it is 36.2 % (held out 36.9 %).
- **Red:** where none of the 8 symmetries is > 0.29. That is 26.6 % (held out 27.7 %).
- **Against D1's own mean of 20** (17.8 % green, 12.7 % red, C's rule; or 12.6 % and 7.9 % under union_veto's
  rule, which the consensus figures use): consensus at least doubles both.
- **Still below the multi-model labels above.**

## The measurements behind it

### Detection (ink found at FPR 0.5 %, 8 items, paired against D's production)

| Reading | Passes | Ink found | Against D |
|---|---|---|---|
| C20 + D20 + D1 | 60 | 0.391 | +0.012 ± 0.016 |
| median of A's and D's 40 views | 40 | 0.390 | +0.011 ± 0.010 |
| median of 100 views (A-D, D1 × 20) | 100 | 0.388 | +0.009 ± 0.013 |
| A20 + C20 + D20 + D1 | 80 | 0.386 | +0.008 ± 0.013 |
| A20 + D20 | 40 | 0.385 | +0.006 ± 0.011 |
| C + D + D1 | 25 | 0.384 | +0.005 ± 0.016 |
| **D's production** | **3** | **0.379** | – |
| E + D1 | 29 | 0.372 | −0.007 ± 0.015 |
| E (A + B + C + D, delivered) | 9 | 0.366 | −0.013 ± 0.014 |
| D1, mean of 20 | 20 | 0.361 | −0.018 ± 0.022 |
| any D ⊕ D1 weight average | 3-20 | 0.30-0.32 | −0.06 to −0.08 |

- **Within noise of each other:** everything from E to C20 + D20 + D1.
- **The 40-100-pass ensembles are better than E** (+0.019 to +0.024, about 2.3 SE), **but not better than D.**
- **Held out by scroll** (thresholds and readings fixed), D is the best fixed reading: 0.379, against E 0.366 and
  D1 0.361.
- **No D1 reading beats D.** More views (56 or 207), unions, medians, trimmed means and learned per-pixel
  combinations of D1's views do not beat its mean of 20, and none survives a held-out scroll (`tta_more`,
  `tta_wide`).

### Labels (at A's recorded production purity, per group: six ESRF items, Paris 4 w02)

| Reading | Passes | Green: found / real errors | Held out | Red: found / wrong | Held out |
|---|---|---|---|---|---|
| A's production (the bar) | 2 | 30.7 % / 0.52 % | – | 23.2 % / 0.25 % | – |
| D's production | 3 | 32.5 % / 0.32 % | 32.8 % | 2.9 % / 0.00 % | 3.3 % |
| **E's mean** | **9** | **41.8 % / 0.39 %** | **46.2 %** | 38.7 % / 0.25 % | 35.5 % |
| **median of A-D production** | **9** | 41.3 % / 0.38 % | – | **40.3 % / 0.19 %** | (39.4 %)¹ |
| E + D1 | 29 | 43.0 % / 0.37 % | 47.2 % | 36.9 % / 0.22 % | 34.7 % |
| median of the 5 production readings | 29 | 43.5 % / 0.41 % | – | 38.7 % / 0.18 % | – |
| A20 + D20 | 40 | 47.3 % / 0.45 % | 47.3 % | 36.6 % / 0.21 % | 36.6 % |
| median of 100 views | 100 | 47.0 % / 0.49 % | (48.2 %)¹ | 40.0 % / 0.19 % | (39.7 %)¹ |
| D1: every one of 8 symmetries | 8 | 30.9 % / 0.3 % | 31.6 % | 26.6 % / 0.2 %² | 27.7 % |
| D1: every one of the 36 views | 36 | 36.2 % / 0.3 % | 36.9 % | 21.9 % / 0.1 %² | 22.7 % |
| D1: mean of 20 | 20 | 17.8 % / 0.15 % | 19.6 % | 12.7 % / 0.07 % | 12.7 % |

¹ The held-out figure of the whole rule search (`approach_g/union_veto.py`): the rule is re-chosen per fold, so it is
not this rule fixed.
² Red where no view says ink (the maximum over the views).

**Noise in the labels:**
- **No bootstrap SE was computed for the labels.** The differences between in-sample and held-out figures run 1-5
  points.
- **Found share jumps at the purity bar:** D1's mean of 20 gives 17.8 % at 0.785 but 12.6 % at 0.79.
- **Two implementations of the same bar:** C's rule (`d1_eval.choose_thresholds`, a 0.005 grid) for the means, and
  `union_veto.choose` (a 0.01 grid) for the medians and D1's consensus.
- **Treat differences under about 4-5 points as ties.** That is why E (9 passes) is the green choice despite A20 + D20's
  +5.5 points in-sample: held out the two are 46.2 % and 47.3 %.
- **If labels must be maximised regardless of cost,** A20 + D20 (40 passes) gives the most consistent green.

## The recipes, exactly

The label rule is the pipeline's own (`ink_detection_iteration` config `compare.certain`, `approaches.certain_tiers`):
- **green:** the probability smoothed by a Gaussian of 0.05 mm over the sheet's surface, ≥ the green threshold;
- **red:** its maximum within ± 0.27 mm ≤ the red threshold, with at least half that window on the surface.

Only the probability map fed to the rule changes.

| Output | Probability map | Threshold |
|---|---|---|
| detection | D: mean of views `base`, `rs1.25_0.8`, `rot180` (forward) | – (the map) |
| green | mean of A (`base`, `rot180`), B (`base`, `rot180`), C (`rot180`, `flipy`), D (as above): each model's mean, then their mean | ≥ 0.695 (the delivered E uses 0.70: within the grid step) |
| red | the same four models' means, per pixel the mean of the middle two | ≤ 0.31 |
| D1 green | per pixel the minimum over D1's 8 symmetry views (`base`, `rot90`, `rot180`, `rot270`, `flipx`, `flipy`, `transpose`, `transverse`) | ≥ 0.75 |
| D1 green (36 views) | the minimum over d1_eval's 36 views | ≥ 0.67 |
| D1 red | the maximum over the 8 symmetry views | ≤ 0.29 |

**Including it in the pipeline (not done):**
- **Today:** `approaches.certain_tiers` reads an approach's probability as the mean of its forward views. E's map
  (`approaches.write_combined`) is the mean of the members' means.
- **What adoption takes:** a per-output choice of the map statistic, for example in the approach's config:
  - `certain.green_map: mean | min | median`;
  - `certain.red_map: mean | max | median_of_members`.
  - The engine already keeps every view's map in the approach's npz, so no extra inference is needed.
- **`tta.py` (the optional TTA grid)** already reduces each approach's 20 views to `mean`, `max` and per-view vote
  counts (`green_n`, `red_n`).
  - D1's consensus panels need only a `min` beside them.
  - `green_n == n` is a close relative of "every view ≥ t", but it smooths each view before voting; the measured
    rule takes the minimum, then smooths.

## Caveats

- **The test set:** eight items from five scrolls, two groups. A detection difference shows only above about
  0.02-0.03.
- **Not tested on PHerc0211 itself:** it has no ground-truth labels, so these choices transfer from the labelled
  scrolls.
- **Fine-tuning moves the thresholds.** A fine-tuned model shifts its probability scale (D1's fine-tune on iteration
  5's labels did, `d1_eval`), so they must be re-chosen after a fine-tune.
- **The crop screen** (`tta_wide`, 6 % of the area) only rules readings out. Its leaders shrank to zero on the full
  items.
