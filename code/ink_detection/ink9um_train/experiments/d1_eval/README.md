# D1's evaluation (plan fixed 2026-11-12, before any score)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

## Result (2026-11-12, run on an RTX A5000; `results/`)

**The top selection** is D1 as the **uniform weight average of its 20k and 25k checkpoints** (`d1_avg_20k-25k`), read
as **the mean of the 20 test-time views** (tta20's, forward), with **D1's own label thresholds: green ≥ 0.785, orange
≥ 0.625, red ≤ 0.245**.
- **Ink found:** 0.361 ± 0.030 (AUC 0.914, AP 0.810).
- **Every held-out scroll:** it is the best fixed reading on each, so the number is not selection optimism.
- **Against the recorded production readings (same pixels):**

  | C | D | A | B |
  |---|---|---|---|
  | 0.362 | 0.380 | 0.323 | 0.284 |

  D1 is level with C's production reading and 0.019 below D's, which is D's greedy average with its 3 views.

**1. Models** (rule 1, D's reading; `results/models.json`).

| Model | Ink found | vs the pick |
|---|---|---|
| 5k / 10k / 15k | 0.294 / 0.257 / 0.301 | −0.056 / −0.093 / −0.049 |
| 20k / 25k | 0.340 / 0.338 | −0.010 / −0.011 (± 0.010) |
| average 10k-25k / 15k-25k | 0.339 / 0.349 | −0.011 / −0.001 |
| **average 20k-25k** | **0.350 ± 0.030** | – |
| greedy average 5k + 20k + 25k | 0.312 | −0.038 ± 0.021 |
| prediction ensemble 20k + 25k (reported) | 0.354 | +0.004 ± 0.007 |

- **5k as a separate model:** the greedy step chose 5k + 20k + 25k from their prediction average (0.365, three models'
  cost), but their weight average reads 0.312. 5k's weights are too far from 20k / 25k to average.
- **Same checkpoint, earlier protocol:** 25k read here scores 0.338, against 0.333 in the earlier lean score.

**2-3. Readings of the average 20k-25k** (36 views; `results/d1_eval.md` has every scored reading).
- **Rule 2 as written** picked the greedy selection, **transpose + 180°: 0.380 ± 0.026**, the best and the cheapest.
- **The held-out check overrules it.** Repeating the whole selection with each scroll left out gives **0.300 held out**.
  On the same folds:

  | Reading | Held out |
  |---|---|
  | The selection procedure | **0.300** |
  | The mean of the 20 | 0.361 |
  | D's reading | 0.350 |
  | Plain | 0.321 |

  - Each fold picks a different set. The PHerc0139 fold picks the 180° turn alone, which reads 0.053 on PHerc0139.
  - The 0.380 is optimism from choosing 2 of 36 views on 8 items.
  - **The mean of the 20 is the best fixed reading on every held-out scroll:**

    | Held-out scroll | Mean of 20 | D's reading |
    |---|---|---|
    | Fragment 6 | 0.282 | 0.269 |
    | PHerc0139 | 0.246 | 0.239 |
    | PHerc0814 | 0.363 | 0.357 |
    | PHerc1667 | 0.221 | 0.198 |
    | Paris 4 | 0.582 | 0.570 |

  - This departs from rule 2 as written. The held-out check was fixed in advance as the honest estimate; using it to
    overrule the pick was decided after seeing it.
- **D1 gains from averaging views; D did not.** For D the mean of 20 was −0.024 below its own reading; for this model it
  is +0.011 above D's reading on the same model.
  - Adding the 16 new views to the average does not help: all 36 give 0.351.
  - No new view helps alone: contrast 0.8 gives 0.327; the tilts, depth blur and sharpening 0.29-0.32.
  - **Moving the depth window is now the worst single view** (2 layers deeper: 0.248). For D those moves were the best
    single views.
- **Single views:** transpose 0.344, mirror y 0.341, in-plane ×1.3 0.340, plain 0.321.

**4. Automatic labels** (the 8 items' pixels, mm²-weighted). D1's own thresholds by C's rule against A's recorded
production purity.
- **The mean of 20:** green 0.785, orange 0.625, red 0.245. Leaving each scroll out: green 0.725-0.815, orange
  0.61-0.64, red 0.24-0.245.
- **Readings without a red threshold:** the picked pair and D's reading have none that stays as pure as A in both
  groups.

| | Green: found / wrong (beyond the fringe) | Orange: found / wrong | Red: found / wrong |
|---|---|---|---|
| D1, mean of 20, own thresholds, all 8 | 17.8 % / 0.39 % (0.15 %), 45.6 mm² | 62.2 % / 8.09 % | 12.7 % / 0.07 %, 127.6 mm² |
| … six ESRF items | 8.0 % / 2.30 % (1.17 %) | 38.6 % / 15.2 % | 8.0 % / 0.25 % |
| … Paris 4 w02 | 21.6 % / 0.10 % (0.00 %) | 71.3 % / 6.46 % | 15.9 % / 0.00 % |
| D1, mean of 20, at D's thresholds, all 8 | 37.7 % / 1.24 % (0.43 %) | 63.4 % / 8.79 % | 27.1 % / 0.26 % |
| A's production (recorded), all 8 | 30.7 % / 1.44 % (0.52 %) | | 23.2 % / 0.25 % |

- **At its own thresholds D1's labels are purer than A's but sparser.** The ESRF group binds: at 0.75 D1's real errors
  there are 1.78 %, against A's 1.27 %.
- **Agreement of the 20 views** (at D1's thresholds), green found / wrong:

  | Views agreeing | Green | Beyond the fringe | Red |
  |---|---|---|---|
  | ≥ 3 | 28.3 % / 1.32 % | 0.52 %, A's level | 22.6 % / 0.79 % |
  | ≥ 5 | 25.0 % / 0.94 % | 0.37 % | – |
  | ≥ 15 | 15.9 % / 0.27 % | 0.10 % | – |

- **Label-view search, indicative only:** in-plane ×1.3 + ×0.7 + thickness ×0.85 + mirror y, green at 0.74, finds 38.3 %
  of the ink at A's purity in both groups (A's production: 30.7 %). It was chosen on these same items and not checked
  held out; given the readings' result, treat it as optimistic.

**What it means.**
- **Rank:** this D1 reading is the best D1 reading measured, level with C and 0.02 below D's production.
- **Steps:** the weight average 20k-25k gains +0.011 over the 25k checkpoint, and the 20 views +0.011 more.
- **Labels:** D1's are the purest of all measured but find less ink at A's purity bar on the ESRF items.

### Resuming D1's training: the expected gain (2026-11-13)

Labels: (m) measured here, (e) estimated.
- **The estimate.** Ink found for the best late weight average, read as the mean of 20 views:
  - resumed to 40k of the 60k schedule: **0.37 (0.34-0.39)**;
  - to 60k, fully annealed: **0.375 (0.33-0.41)**;
  - now: 0.361 (m).

  So **+0.01 to +0.015** expected (e). The chance the true gain exceeds +0.02 is ~20-30 %, and +0.05 ~3-8 %.
- **Detectability.** A paired difference on 8 items is visible only above ~+0.02-0.03. **+0.1 from training alone is
  under 3 %** (e). The largest single steps measured in this project are +0.03 to +0.06 (D's network, scroll
  pretraining, the A-D ensemble, D1's augmentation).
- **For resuming:**
  - the learning rate is still 64 % of its peak;
  - cool-down and averaging studies;
  - heavy augmentation favours longer schedules.
- **Against resuming:**
  - Every earlier run here peaked by 20-35k on these items; D fell after 25k, and D's annealed 43k model scored badly.
  - D1 was flat from 20k to 25k (0.340 / 0.338, m), and its AUC / AP did not rise from 15k to 25k (m).
  - Weight averaging and the 20 views already took +0.022 (m).
- **The advice.**
  1. A 5k-step cool-down probe from 25k first: `INK9UM_COOLDOWN`, ~25 min on a B200 / ~1 h on a 5090. Stop if it reads
     below the 20k+25k average by more than 2 paired SE.
  2. If it holds, resume the schedule to 60k: ~2.8 h B200 / ~7 h 5090, plus rebuilding the data.
  3. Choose by a rule fixed beforehand: uniform late averages against the current one, 2 paired SE better and no
     held-out scroll worse.
- **Larger gains** would more plausibly come from more labels on the weak items, scroll-CT pretraining of D1's encoder,
  ensembling D1 with C and D, or a larger test set.

**What it answers:** how well approach D1 can read with what it already has. That covers its five checkpoints, their
weight averages, and every test-time view its training makes plausible, combined. It then asks what automatic labels
the best reading gives.

The terms (2026-11-12):
- **D1 only.** A, B, C and D are not run; they appear only through their recorded numbers (`../tta20/results/`: the
  same eight items, pixels, rules and scorer, forward reading).
- **No training.** The run is not resumed past 25k.
- **One box.** or similar, with its own disk; the stages run one after another.

## What D1's training suggests trying

D1 was trained with the curated graph plus the geometric, contact and ink augmentation (`../contact_flatten_aug`). A
model that has learned an invariance gives *different but in-distribution* readings of the same sheet under that
transform, and averaging such readings lowers the variance. For D this did not pay: its mean of 20 views was −0.024
below its 3-view reading (`../tta20`), and those views were outside what D was trained on. D1 was trained on them.

| Lever | D1's training range | Test-time form (this run) | Why it may help |
|---|---|---|---|
| Weight averages | 5 checkpoints of one run at 64-100 % of the peak learning rate | uniform 10k-25k, 15k-25k, 20k-25k; the greedy average | the biggest lever so far: D's greedy average beat its best checkpoint by +0.045 |
| Symmetries | rotations, transposes (curated graph) | the 8 of the square | C's best reading is 180° + mirror y |
| In-plane scale | 0.87-1.15, tail 0.7-1.42 | ×0.7, 0.8, 0.9, 1.15, 1.3 | the writing's size differs between scrolls |
| Voxel size (all axes) | 0.8-1.25, tail 0.65-1.55 | ×0.8, 0.9, 1.12, 1.25 | the scans' voxel sizes differ (7.9-9.6 µm) |
| Thickness (depth only) | 0.8-1.25, tail 0.62-1.6 | ×0.8, 0.85, 1.15, 1.25; D's depth ×1.25 / in-plane ×0.8 | papyrus thickness and compression |
| Depth window | offsets, tilts, ripples of the mesh | the window moved ±1, ±2 layers | D's best single views were the window moves |
| Tilt (oblique) | 0-25°, tail to 38° | the deeper layers leaning 12° along x and y, both ways (new `shx` / `shy` views) | the mesh normal is never exact |
| Contrast curve | gamma 0.7-1.5; ink contrast re-scaled | gamma 0.8, 1.25 (new `gamma` view) | ink is bright on some scans, dark on others; a linear change is no view (the per-window normalisation removes it) |
| Point spread | low-pass b 0.5-3; depth blur 0.5-1.2 layers | in-plane blur 0.8, 1.2; depth-only blur 0.8 (new `zblur`); unsharp 0.5 (new `sharp`) | scans differ in sharpness, more along depth |
| Labels | – | D1's own thresholds; agreement of k views; the view set with the most green at A's recorded purity | D1 has used D's thresholds so far |

The new views are in the pipeline's engine (`ink_detection_iteration/src/ink_iter/ink9um_infer.py`, tested in its
`tests/test_approaches.py`), so a chosen reading can be used in production as it is.

## Stages and rules

`d1_eval.py` (`models`, `views`, `search`, `report`); `tests/test_d1_eval.py` runs every rule and the selection on
synthetic items.
- **Metric:** ink found at FPR 0.5 %, the 8-item mean; the 1 mm block bootstrap with draws fixed per item, so every
  difference within this run is paired.
- **Reading:** forward only, each reading the mean of its views' probabilities, as the pipeline reads.

1. **Models** (GPU ~30-45 min, then CPU).
   - Candidates:
     - the 5 checkpoints (5k-25k);
     - the uniform averages 10k-25k, 15k-25k and 20k-25k;
     - the greedy average: the best 5 checkpoints added one by one while their prediction average rises, then their
       weight average read.
   - Each candidate is read with D's production reading (plain, depth ×1.25 / in-plane ×0.8, 180°).
   - **Rule 1:** the model is the candidate with the highest mean.
   - Reported only:
     - the prediction ensemble of the two best checkpoints (two models' cost).
2. **Views** (GPU ~35-50 min). The chosen model is read through 36 views: `../tta20`'s 20 (so D1 sits beside A-D's
   recorded per-view numbers) and the 16 above.
3. **Reading search** (CPU).
   - Candidates:
     - every single view;
     - the families: symmetries, scales, voxel, thickness, depth window, contrast, point spread, tilt;
     - D's, A's and C's readings;
     - the mean of tta20's 20, and all 36;
     - a greedy forward selection (Caruana et al. 2004) of up to 12 views.
   - Scoring: a screen by point estimate, then the best 12 plus the fixed ones scored with the bootstrap.
   - **Rule 2:** the reading is the cheapest (fewest views) within one paired SE of the best.
   - **Held out:** the whole selection (greedy and rule 2) is repeated leaving each of the 5 scrolls out and scored on
     that scroll. Its item mean is the honest estimate, against D's reading and the mean of 20 on the same folds.
     36 views on 8 items invite optimism, and this measures it.
4. **Automatic labels** (CPU).
   - **Rule 3, D1's own thresholds:** C's label-study rule against A's *recorded* production purity on the same
     pixels (`../tta20/results/A_scores.json`).
     - Green / orange: the loosest threshold whose real errors (wrong beyond the 0.1 mm fringe) are no larger a share
       than A's, in each group (six ESRF items, Paris 4 w02).
     - Red: the loosest whose wrong share is no larger than A's in each group. A's per-item red values are not
       recorded, so groups stand in for C's items.
     - Thresholds are also chosen leaving each scroll out and scored on it.
   - Reported for the picked reading, D's reading, the mean of 20 and the greedy:
     - green / orange / red found and wrong in mm², at D's thresholds and at its own;
     - green where ≥ k of the views agree (F≥k);
     - the label-view search: the views whose mean gives the most green at A's recorded purity, greedy, up to 10.
**Not included, and why:**
- A-D's inference and training.
- **BN statistics re-estimated for the averages:** it needs the 92 GB training data, and D's averages worked without
  it.
- **Test-time adaptation** (per-sheet batch-norm or entropy tuning): it changes the model per sheet, which is not a
  reading the pipeline can use as it is.
- **The window moved by ±3:** the items' renders hold 21 layers, which allows ±2.
- **Larger tiles:** the pipeline's engine has no per-view tile size.

**Comparisons.**
- Within this run everything is paired.
- Against A-D's recorded tta20 numbers, comparisons are unpaired but on the same pixels and scorer: D 0.380 (its
  reading), 0.355 (mean of 20); C 0.362; A 0.323.
- D1's earlier lean score (0.333 at 25k) used the sentinel's two-direction 4-pass with rank averaging: another
  protocol. Its 25k checkpoint is re-scored here.

## Machine

An NVIDIA GPU with ≥ 24 GB (RTX 3090 / 4090 / A5000 / L40S: inference only), ≥ 16 vCPU, ≥ 64 GB RAM, ≥ 150 GB
disk. The stages: `d1_eval.py models | views | search | report`, on the items of `../depth_search/`
(`DS_ROOT=... INK9UM_DATA=... INK9UM_RUNS=... INK9UM_LAYOUT=all1 D1_CKPTS=<D1's checkpoints>`).

**Times (estimates, a 24 GB card):**

| Step | Time |
|---|---|
| Setup | 0.5-1 h |
| Models | ~0.5-0.75 h |
| Views | ~0.6-0.8 h |
| Search and labels (CPU; the label-view search the longest) | 0.5-1.5 h |
| **In all** | **~3-5 h** |

Speeds are scaled from tta20, which read 4 approaches × 20 views on these items within an hour on an RTX A4500;
D1's network is heavier.

**Kept afterwards:**
- in the repository (`results/`): `models.json`, `search.json`, `d1_eval.md`;
- the maps were not kept: `d1_eval.py views` re-makes them.
