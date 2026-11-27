# A wide search of D1's views on tiny crops (2026-11-13)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**The question:** about 200 different ways of presenting the sheet to D1 (its training augmentations and harsher
ones), on a tiny sample. Do any of them find ink the others miss, and does any combination of them do better than
the production reading?
- **Combinations tested:** means, medians, unions, consensus and a learned per-pixel combination.
- **Rare views count:** a view that finds ink no other view finds must not be averaged away, so each view is also
  judged by what it adds.

The full items are not run unless asked. The plan below was fixed before any score.

## The sample

- **One crop per item:** the window with the most labelled ink (`crops`). Two on the hardest scrolls:

  | Item | Window | Ink px | Scored px |
  |---|---|---|---|
  | Fragment 6, window 1 | 768 | 138k | 590k |
  | Fragment 6, window 2 | 768 | 43k | 408k |
  | PHerc0139 region | 768 | 23k | 90k |
  | PHerc0139 block | 768 | 24k | 95k |
  | PHerc0814 region | 768 | 60k | 160k |
  | PHerc0814 block | 768 | 61k | 161k |
  | PHerc1667, window 1 | 768 | 46k | 236k |
  | PHerc1667, window 2 | 768 | 42k | 146k |
  | Paris 4 w02 fine | 512 | 98k | 262k |
  | Paris 4 w02 dls | 512 | 98k | 212k |

  - Each crop is cut from its render with 128 px of context.
  - Total: 5.2 Mpx scored windows, about 6 % of the items' area.
- **Checked before use** (`validate`):
  1. The plain view and the production reading computed on the crop match those of the full render on the window.
  2. The 56 views scored on the full items (`../tta_more`) rank the same on the crops (Spearman).
  - A crop that ranks views differently from the full items cannot screen them.

## The 207 views

All are of D1 = the weight average of 20k + 25k. Each in-plane geometric view is mapped back onto the original grid.
`ink9um_infer.py` documents each view.

| Family | n | From | Settings |
|---|---|---|---|
| symmetries | 8 | curated: 90° turns, transposes | the 8 of the square |
| rotations | 16 | curated: free rotation (p 0.5) | 15°-345°, between the 90° turns |
| in-plane scale | 14 | flatten: in-plane 0.87-1.15, tail 0.7-1.42 | 0.6-1.5 |
| voxel size | 9 | flatten: voxel 0.8-1.25, tail 0.65-1.55 | 0.65-1.55 |
| thickness | 12 | flatten: thickness 0.8-1.25, tail 0.62-1.6 | 0.62-1.6 |
| anisotropic | 10 | flatten: aniso 0.8-1.25 | 0.8-1.25 per axis |
| shear | 10 | flatten: shear 0.15 | ±0.1, 0.15, ±0.2 |
| elastic | 10 | flatten: length 20-80 px | 20-80 px, 2 seeds each |
| flatten draws | 12 | flatten: all at once | rotation, scale, shear and elastic drawn from D1's ranges |
| window grid | 3 | – | the sheet moved 32, 64, 96 px |
| depth shift | 10 | depth jitter ±2 | ±1, ±2 layers; ±0.5, ±1.5, ±2.5 (fractional) |
| depth warp | 12 | flatten: depth offset field, ripple | 0.5-1.5 layers; ripple 16-64 px |
| tilt | 12 | oblique: 0-25°, tail 25-38° | 8-24° in 8 directions |
| gamma | 14 | curated: gamma and gamma from the bright end 0.7-1.5 | 0.6-1.6 |
| blur and sharpen | 15 | curated: blur, sharpen; lowpass: depth spread | in-plane 0.5-2 px, depth 0.5-2.2 layers, sharpen 0.3-1.5, 3 × 3 median |
| scan resolution | 9 | lowpass: phase b 0.5-3, tail 3-8; curated: low resolution 0.25-1 | b 0.5-8; low resolution 0.35-0.7 |
| noise and gain | 7 | curated: noise, illumination, brightness gradient | noise 3-6 grey levels; per-layer gain; in-plane gain |
| harsh | 3 | outside training | intensities inverted; histogram equalised; depth reversed |
| symmetry × scale or warp | 21 | the best single views combined | 7 symmetries × (in-plane 1.3, 0.9, elastic 20 px) |

**Not usable as views:**
- contact with a neighbouring winding (needs another sheet);
- the ink-contrast edit (needs the labels).

## What is measured

There are two goals (2026-11-13):
1. **Detection:** the most ink for the fewest wrong marks. This is ink found at a fixed false-positive rate: 0.1 %,
   0.5 % (the main one) and 2 %, with the 1 mm block bootstrap's paired SE for the short list.
2. **Confident labels:**
   - **green (sure ink):** the most ink while its real errors (beyond the 0.1 mm fringe) stay at A's recorded
     production level in each group;
   - **red (sure no ink):** the most no-ink while its wrong share stays at A's;
   - each also with the thresholds chosen leaving each scroll out (`../approach_g/union_veto.py`'s rule).

Every way of combining the views competes on both. The comparison is against production: the mean of tta20.

1. **Every view alone,** and each family's mean.
2. **Order statistics per pixel, at every k:** the k-th largest of a pool, from k = 1 (the union: any view says
   ink) to k = n (the intersection: all do).
   - Pools: tta20, the symmetries, the older 36, all 207, the symmetries × scale or warp, every in-plane geometry.
   - Plus trimmed means.
3. **What each view adds to production.** This is the "if 5 of 200 uncover ink" test:
   - the union of production and the view at the same total false-positive rate (each mapped to the distribution
     of its own no-ink values, the larger kept);
   - the ink only that view finds, and the no-ink only it marks, each at its own FPR 0.5 % threshold.
4. **Random subsets:** n = 1-128 views, 40 draws each.
5. **Selections,** each chosen on four scrolls and scored on the fifth:
   - greedy forward selection (16 steps over all 207);
   - the top n by single score;
   - the best fixed reading of everything above.
6. **A learned per-pixel combination,** trained on four scrolls (class-balanced, 300k pixels per item) and scored on
   the fifth:
   - logistic regression on every view's logit;
   - a small network (one hidden layer of 32);
   - logistic regression on 8 per-pixel statistics.
7. **Labels** for:
   - production;
   - the mean and median of all;
   - per pool: green where all but k − 1 views say ink, red where all but k − 1 say no ink (k = 1, 2, 5 %, 10 %,
     25 % of the pool);
   - the learned combinations;
   - and the label rule itself chosen on four scrolls and scored on the fifth.

**How it runs fast:**
- Every reading is scored on the GPU in batches: all k-th order statistics of a pool from one sort; random subsets
  as one matrix product; every greedy candidate in one pass.
- The batched score equals `readings._tpr` to 4 × 10⁻⁹.
- Only the short list goes through the bootstrap.

**Decision rule:**
- **A view or combination is a candidate for the full items only if** its held-out score (or, for a single view or a
  fixed family, its crop score) beats production by more than one paired SE, or its held-out labels beat
  production's.
- **No item scores or selections are drawn from the full items.**

> **The decision across all experiments:** [`../BEST_READINGS.md`](../BEST_READINGS.md).

## Result (2026-11-13, 2 × RTX 5060 Ti; `results/`)

**None of the 207 views, and no way of combining them, finds more ink than production in a way that survives a
held-out scroll or the full items. Consensus across views remains the clear win for the confident labels.**

### Speed

| Step | Time |
|---|---|
| Inference: 207 views on the 10 crops | 13.4-14.3 min (both GPUs) |
| Scoring: 635 readings, 207 unions, the subset curves and the held-out selections | 20 s |
| Learned combinations (3 kinds × 5 folds) | 38 s |
| Bootstrap of the short list (55 readings) | 92 s |
| Labels (50 readings) | 13 s |
| Loading the maps | 90 s the first time, then cached |

### Are the crops a fair sample?

- **The crop maps match the full renders** on the same window. Production: correlation 0.990-1.000. Plain view:
  0.96-1.00. The lower values come where the model's windows fall elsewhere on the crop.
- **The crops rank views only moderately like the full items:** Spearman 0.52 (Pearson 0.62) over the 56 views
  scored on both.
- **The crops' leaders that exist among the full-item maps do not hold up there** (`confirm_full56.py`; the full
  items' production is 0.361):

  | Reading | Crops, against production | Full items, against production |
  |---|---|---|
  | mean of the 8 symmetries | +0.020 ± 0.009 | −0.003 ± 0.008 |
  | 7th largest of the 8 symmetries | +0.028 ± 0.011 | −0.004 ± 0.009 |
  | 180° turn alone | +0.022 ± 0.020 | −0.042 ± 0.020 |
  | production OR mirror x | +0.028 ± 0.009 | +0.003 ± 0.007 |
  | production OR mirror y | +0.013 | +0.009 ± 0.010 |

- **What this means:** the crops show where a view or rule can be ruled out. Gains of 0.02-0.04 on them are mostly
  sampling noise. 6 % of the area holds too few independent ink regions.

### Detection on the crops (ink found at FPR 0.5 %; production 0.344)

- **Single views:**

  | View | Ink found |
  |---|---|
  | rotation 195° | 0.384 |
  | flatten draw 7 | 0.383 |
  | flatten draw 3 | 0.378 |
  | 180° + elastic | 0.372 |
  | rotation 165° | 0.372 |
  | 180° turn | 0.366 |
  | plain | 0.298 |

  - These are the best of 207, so they are flattered by the choice.
  - The 180° turn is 0.319 on the full items, against plain 0.321.
  - Inverted intensities (0.002) and reversed depth (0.009) blind the model. The depth shifts of 1.5-2.5 layers,
    low resolution 0.35 and rotations of 45-60° are the weakest of the rest (0.19-0.24).
- **Family means:**
  - symmetries 0.363;
  - flatten draws 0.360;
  - symmetry × scale or warp 0.359;
  - all 207: 0.340;
  - depth shift 0.286;
  - harsh 0.134.
- **Random subsets:** 1 view 0.295, 4 views 0.329, 16 views 0.336, 64-128 views 0.340. The same plateau as on the
  full items.
- **Order statistics over all 207:**

  | Reading | Ink found |
  |---|---|
  | union (any view) | 0.256 |
  | 10th largest | 0.281 |
  | 50th largest | 0.316 |
  | 100th largest | 0.331 |
  | 180th largest | 0.344 |
  | 200th largest | 0.348 |
  | the intersection | 0.074 (the blind views drag it down) |

  - Over the 8 symmetries the near-intersection is the best order statistic (7th of 8: 0.371). On the full items it
    gives 0.357.
- **Rare views:**
  - **On its own threshold**, a single view finds up to 9.4 % of the ink production misses (flatten draw 7). It also
    marks 0.29 % of the no-ink production leaves alone.
  - **At the same false-positive rate**, the union with production gains up to +0.056 on the crops (the best of 207).
  - **On the full items**, the union with each symmetry gains +0.002 to +0.009, within noise.
  - So the extra ink a rare view finds comes with about as much extra false ink.
- **Selections, chosen on four scrolls and scored on the fifth:**
  - **top n by single score: 0.369** (+0.025);
  - the best fixed reading 0.356;
  - greedy 0.337;
  - production 0.344.
  - The top n gains on PHerc0814 (+0.04) and Paris 4 (+0.09), and loses on PHerc1667 (−0.04) and Fragment 6. It was
    not confirmed on the full items: its leading views are not among the full-item maps.
- **Learned per-pixel combinations, held out by scroll:**
  - logistic on every view 0.337 (−0.007 ± 0.017);
  - logistic on 8 statistics 0.333 (−0.010 ± 0.012);
  - the small network 0.251 (−0.092; it overfits the four training scrolls).

### Labels on the crops (at A's recorded purity; held out = thresholds chosen on the other scrolls)

| Reading | Green found / wrong / real errors | Held out | Red found / wrong | Held out |
|---|---|---|---|---|
| production | 20.7 % / 1.7 % / 0.7 % | 19.5 % | 9.2 % / 0.0 % | 10.5 % |
| every one of the older 36 ≥ 0.59 | **34.5 %** / 2.5 % / 0.7 % | 36.6 % (real 1.5 %) | – | – |
| every one of symmetry × scale or warp (21) ≥ 0.59 | 33.6 % / 2.7 % / 0.8 % | **32.9 %** (0.8 %) | – | – |
| every in-plane geometry view (104) ≥ 0.49 | 33.4 % / 2.8 % / 0.6 % | 34.4 % (1.0 %) | – | – |
| all but 9 of 207 ≥ 0.60 | 32.8 % / 2.2 % / 0.6 % | 34.1 % (1.1 %) | – | – |
| every one of the 8 symmetries ≥ 0.73 | 24.8 % / 1.3 % / 0.5 % | 26.9 % (0.7 %) | – | – |
| all but 1 of symmetry × scale or warp ≤ 0.35 | – | – | **21.4 %** / 0.2 % | **21.1 %** |
| every one of the older 36 ≤ 0.38 | – | – | 20.6 % / 0.2 % | 20.1 % |
| every one of tta20 ≤ 0.35 | – | – | 18.7 % / 0.2 % | 18.6 % |
| learned logistic (held out) | – | – | 13.0 % / 0.1 % | 13.0 % |

- **Consensus gives 1.6× production's green and 2.3× its red.** The same finding as `../tta_more` on the full items:
  green 36 % from the 36 views, red 27 % from the 8 symmetries.
- **The 207-view pools do not beat the older 36 for labels.**
- **The best rule chosen on four scrolls and scored on the fifth:** green 35.5 % and red 21.6 %. On the held-out
  scroll the picked red rule's wrong share (1.4 %) exceeds A's, so the pool and k should be fixed in advance, not
  re-picked per scroll.

### What it means

- **Detection: nothing found here beats production.** The views that look best on the crops are 180°-like rotations
  and two of the flatten draws.
  - The leaders checkable on the full items shrank to zero.
  - The rest (rotation 195°, 165°, flatten draws 3 and 7) would need about 2 minutes of inference on the full items
    to check. Not run, as asked.
- **Labels: use consensus.**
  - Green: every view of a strong pool agrees (the 36 views, or the 21 symmetry × scale or warp).
  - Red: all but one agree on no ink.
- **For a larger screen,** the crops need more independent area per scroll (more, smaller windows spread over each
  item) before gains of a few points can be trusted.

## Run book (the approach-G box)

```
DS_ROOT=/workspace/de INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1
python tta_wide.py crops
CUDA_VISIBLE_DEVICES=0 python tta_wide.py infer 0 2 &  CUDA_VISIBLE_DEVICES=1 python tta_wide.py infer 1 2
python tta_wide.py validate
python tta_wide.py score
```
