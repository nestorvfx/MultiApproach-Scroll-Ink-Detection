# More views for D1: does averaging keep improving it? (2026-11-13)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**The question:** D1 already reads each sheet through 20 views and averages them. Would more, different views keep
improving it? The new views come from what D1 was trained on, especially the distortions of a flattened render.
- If so, more inference buys more letters and fewer false marks.
- If not, where does it stop, and why?

The plan below was fixed before any score.

## Why averaging views helps, and where it should stop

Each view is a slightly different, equally valid look at the same sheet. The model's errors on it are partly the
same in every view and partly specific to that view.
- **Averaging cancels the view-specific part.** With n views whose errors correlate by ρ, the error variance of the
  mean is ρσ² + (1 − ρ)σ²/n. It falls quickly over the first few views, then levels off at ρσ².
- **The shared part does not cancel.** Errors that every view makes, because the model itself is wrong there, stay.
- **A view that is worse on its own adds its own bias.** It helps only if what it adds in independence outweighs
  that.

What we have already measured for D1 (`../d1_eval`):
- 8 symmetries: 0.357.
- tta20: 0.361.
- All 36 views: 0.351.

So the curve may already be flat or falling. This experiment measures it properly: with random subsets of each size,
not one hand-picked order, and with a held-out check of any selection.

## The views

D1 is the weight average of checkpoints 20k + 25k (`../d1_eval`'s selection). The test set is the eight sentinel
items (`../tta20`'s parts and pixels, forward reading).

There are 56 views:
- **tta20's 20.** D1's production reading is their mean.
- **d1_eval's 16:** scale, contrast, blur, sharpening and tilt.
- **20 new ones,** each from an augmentation D1 was trained with. They are not used as TTA here yet, or only at
  other settings.

| View | From D1's training | What it does |
|---|---|---|
| `ra22.5`, `ra45`, `ra67.5` | free in-plane rotation (curated graph, p 0.5) | rotation by an angle between the 90° turns |
| `an1.2_0.85`, `an0.85_1.2` | flatten: anisotropic scale 0.8-1.25 | content stretched along one axis, compressed along the other |
| `skx0.15`, `sky0.15` | flatten: shear up to 0.15 | in-plane shear |
| `el20_1`, `el40_2`, `el80_3` | flatten: elastic, correlation 20-80 px | a smooth random displacement, 1.4 / 2.8 / 5.6 px |
| `fw1`, `fw2`, `fw3` | flatten, all at once | rotation, per-axis scale, shear and elastic, drawn from D1's ranges |
| `sft64` | – | the sheet shifted half a window stride: the model's windows fall elsewhere (no resampling) |
| `dw0.75_1` | flatten: depth offset field | the depth read 0.75 layers (std) off, varying smoothly: a mesh that drifts off the face |
| `rip0.75_32` | flatten: ripple | a 0.75-layer corrugation of 32 px wavelength |
| `ob45_12` | oblique: tilt 0-25° in any direction | a 12° tilt along the diagonal (d1_eval tilted along x and y only) |
| `pg1.5` | lowpass: over-retrieved phase reconstruction | H(k) = 1 / (1 + 1.5 k²) in 3-D |
| `lr0.5` | curated: low resolution 0.25-1 | down by 2 along every axis, then back up |
| `gi0.8` | curated: gamma from the bright end | 255 (1 − (1 − v/255)^0.8) |

- **Geometric views are mapped back exactly.** Each in-plane warp is undone on the probability map: every pixel is
  read at its warped position. The canvas holds the whole warped sheet, so nothing is cut off.
- **Tests check the mapping:** a layer warped and taken back matches the original. `check` then verifies
  registration on the real maps.
- **Not usable as views:** contact with a neighbouring winding needs another sheet. The ink-contrast edit needs the
  labels.

## What is measured

The metric throughout is ink found at FPR 0.5 %, with paired SE from the 1 mm block bootstrap.

1. **Every view alone.**
2. **Family means:** tta20, the 36, the new 20, all 56, the symmetries, the rotations, the new warps, every in-plane
   geometry, depth and tilt, scan and intensity.
3. **Is more better?**
   - The mean of n views chosen at random, n = 1 … 56, with 60 subsets per size.
   - Drawn from all 56, from the new 20, and from the 36.
   - Reported as the mean with the 10th-90th percentile range.
4. **Can a selection beat the plain average?** Both are chosen on 4 scrolls and scored on the 5th, because picking on
   the scored items flatters (`../d1_eval`: 0.380 picked, 0.300 held out).
   - Greedy forward selection: up to 24 steps, a view may repeat.
   - The mean of the top n views by single score, with n chosen on the training scrolls.
5. **Order statistics per pixel over the 56:**
   - median;
   - trimmed means;
   - the k-th largest (k = 1 is the union, any view says ink; k = 56 the intersection).
6. **Labels** for the leading readings: green and red at A's recorded production purity, with thresholds also chosen
   leaving each scroll out (`../approach_g/union_veto.py`'s rule).
   After the first label run, consensus by pool size was added: green from every view (the minimum), red from no
   view (the maximum), over 8, 20, 36 and 56 views.

**Decision rule:** a reading replaces tta20 only if its held-out score beats tta20's by more than one paired SE and
its labels are at least as good.

> **The decision across all experiments:** [`../BEST_READINGS.md`](../BEST_READINGS.md).

## Result (2026-11-13, 2 × RTX 5060 Ti; `results/`)

**The answer: for finding ink, more views stop helping after about 8 good ones, and weaker views make the average
worse. For confident labels, more views do help, but through agreement (all views must say ink), not averaging.**

| | Production: mean of tta20 | Best found here |
|---|---|---|
| Ink found (detection) | 0.361 | nothing beats it held out (greedy selection 0.364 held out, +0.003) |
| Green at A's purity (labels) | 12.6 % | **36.2 %**: every one of d1_eval's 36 views ≥ 0.67 (held out 36.9 %); 30.2 % from tta20's own 20 at no extra cost |
| Red at A's purity | 7.9 % | **26.6 %**: none of the 8 symmetries > 0.29 (held out 27.7 %); 19.7 % from tta20's own 20 |

**1. Detection: more views level off, weaker ones drag the mean down** (ink found at FPR 0.5 %, paired SE against
production).

| Mean of | Views | Ink found | Against production |
|---|---|---|---|
| tta20 (production) | 20 | **0.361** | – |
| rotations: 8 symmetries + 22.5°, 45°, 67.5° | 11 | 0.358 | −0.003 ± 0.008 |
| 8 symmetries | 8 | 0.357 | −0.003 ± 0.008 |
| symmetries + the new warps | 22 | 0.356 | −0.005 ± 0.006 |
| d1_eval's 36 | 36 | 0.352 | −0.009 ± 0.005 |
| every in-plane geometry | 35 | 0.349 | −0.012 ± 0.006 |
| all 56 | 56 | 0.345 | −0.016 ± 0.007 |
| the new 14 in-plane warps | 14 | 0.334 | −0.027 ± 0.011 |
| the new 20 | 20 | 0.328 | −0.033 ± 0.011 |
| depth and tilt | 12 | 0.320 | −0.040 ± 0.015 |
| scan and intensity | 8 | 0.308 | −0.053 ± 0.013 |

- **Random subsets** (the mean of n views drawn at random, 60 draws per size; 10th-90th percentile):

  | n | From all 56 | From the new 20 | From the 36 |
  |---|---|---|---|
  | 1 | 0.305 (0.282-0.325) | 0.306 | 0.307 |
  | 4 | 0.333 (0.319-0.349) | 0.328 | 0.337 |
  | 8 | 0.338 (0.320-0.352) | 0.328 | 0.344 |
  | 16 | 0.341 (0.331-0.351) | 0.328 | 0.348 |
  | 32 | 0.342 (0.337-0.348) | – | 0.351 |
  | 56 | 0.345 | – | – |

  - The gain is almost all in the first 4-8 views. From 16 to 56 it adds 0.004.
  - Random sets from the new 20 stop at 0.33 by 6 views.
  - No random 20 reaches tta20's 0.361: which views matters more than how many.
- **The new views alone are mostly weaker than the plain view** (0.321):

  | View | Ink found | Against plain |
  |---|---|---|
  | elastic 20 px | 0.344 | +0.023 ± 0.018 (the best new one) |
  | windows moved by 64 px | 0.330 | +0.009 |
  | stretch, shear, the flatten draws 2-3, 22.5° rotation, gamma from the bright end | 0.29-0.32 | at or below |
  | 45° rotation | 0.254 | −0.067 |
  | flatten draw 1 (a 40° turn) | 0.260 | −0.061 |
  | depth offset field | 0.284 | −0.037 |
  | phase low-pass | 0.290 | −0.031 |
  | low resolution | 0.292 | −0.029 |
  | ripple | 0.295 | −0.026 |

  - D1 was trained with all of these, yet reads worst at angles between the 90° turns.
- **Per-pixel order statistics over the 56 do not beat the mean:**
  - median 0.339;
  - trimmed means 0.341-0.343;
  - 14th largest 0.327;
  - **the union** (the maximum) 0.229: any view that sees "extra" ink brings more false ink with it;
  - the intersection (the minimum) 0.324;
  - the median of tta20 0.355.
- **Selection does not survive a held-out scroll:**
  - **Greedy forward selection** on all items reaches 0.395. It is mostly transpose and 180° turn, repeated as
    weights, plus a few others.
  - Chosen on four scrolls and scored on the fifth it gives **0.364**, against production's 0.361. Per scroll:
    - PHerc0139: +0.020;
    - PHerc0814: +0.024;
    - PHerc1667: −0.049;
    - Fragment 6: −0.009;
    - Paris 4: −0.002.
  - **The top n views by single score:** 0.318 held out.
  - **By the rule fixed beforehand nothing replaces tta20 for detection.**

**2. Labels: agreement across views is a large gain** (green: the most ink found while the real errors stay at A's
recorded production level in each group; red: the most no-ink while the wrong share stays at A's;
`../approach_g/union_veto.py`'s rule; held out = thresholds chosen on the other scrolls).

| Reading | Green: threshold, found / wrong / real errors | Held out | Red: threshold, found / wrong | Held out |
|---|---|---|---|---|
| mean of tta20 (production) | 0.79, 12.6 % / 0.3 % / 0.1 % | 14.8 % | ≤ 0.24, 7.9 % / 0.0 % | 7.9 % |
| mean of all 56 | 0.78, 21.8 % / 0.5 % / 0.2 % | 22.9 % | 7.5 % | 7.5 % |
| **every view ≥ t: 8 symmetries** | 0.75, 30.9 % / 0.7 % / 0.3 % | 31.6 % | – | – |
| every view ≥ t: tta20 | 0.72, 30.2 % / 0.9 % / 0.3 % | 31.8 % | – | – |
| every view ≥ t: the new 20 | 0.70, 33.4 % / 1.1 % / 0.3 % | 33.7 % | – | – |
| every view ≥ t: the 36 | 0.67, **36.2 %** / 1.4 % / 0.3 % | **36.9 %** | – | – |
| every view ≥ t: all 56 | 0.65, 36.3 % / 1.5 % / 0.4 % | 36.7 % | – | – |
| 2nd / 5th smallest of 56 ≥ t | 0.70 / 0.75: 32.7 % / 26.7 % | 33.5 % / 28.1 % | – | – |
| **no view > r: 8 symmetries** | – | – | ≤ 0.29, **26.6 %** / 0.2 % | **27.7 %** |
| no view > r: tta20 | – | – | ≤ 0.29, 19.7 % / 0.1 % | 21.3 % |
| no view > r: the 36 | – | – | ≤ 0.31, 21.9 % / 0.1 % | 22.7 % |
| no view > r: all 56 | – | – | ≤ 0.32, 19.3 % / 0.2 % | 19.2 % |
| no view > r: the new 20 | – | – | ≤ 0.28, 13.7 % / 0.1 % | 15.7 % |

- **Green from consensus** (the minimum over the views) triples D1's green at the same purity, and it holds up held
  out.
  - It grows with the number of views up to about 36: 31 % from 8 views, 36 % from 36, then flat.
  - Requiring agreement removes each view's own false marks, so a lower threshold stays pure.
- **Red from "no view says ink"** (the maximum) is best with few, strong views: the 8 symmetries give 26.6 %. Every
  extra view is another chance for one of them to fire, so 56 views give less (19.3 %).
- **For scale:** A's production gives 30.7 % green and 23.2 % red; approach G's median of 100 views over five models
  gives 47.0 % and 40.0 %. D1's consensus labels beat A's but stay below the model ensemble.
- **The consensus rules were added after the first label run.** That run showed the intersection of the 56 views.
  Their held-out columns are the check on them.

**3. Registration, and an offset in D1's output** (`results/check.json`, `results/reg_sym.json`).
- **The new warps are mapped back correctly.**
- **The test:** on each part's centre, the shift (within ±3 px) at which a view's map best matches the plain view's.
  - Most parts sit at (0, 0) for every new warp.
  - The exceptions are 1-3 px offsets on the ESRF items.
- **Exact views show the same offsets.** These are the 90° turns and mirrors, whose inverses are exact array
  operations:
  - mirror in x: (0, 2-3);
  - mirror in y: (2-3, 0);
  - 180°: (2-3, 2-3);
  - transpose: (0, 0).
- **What it means:** on the ESRF items D1's output sits about 1-1.5 px off its input along both axes; not on
  Paris 4. Mirrored or turned views carry that offset mirrored, so their mean is smeared by a pixel or two there.
- **A follow-up worth testing:** align the views (or correct the offset) before averaging or taking the consensus.

## What it means for the next step

- **Averaging more views will not find more ink.** The production 20 are already at the plateau. Every family of
  new views, alone or added, lowers the mean.
- **The union does not reveal hidden ink either.** At any threshold, the views that mark extra ink mark more extra
  non-ink.
- **The gain is in the labels:** D1's green from the consensus of its views (30 % from the production 20, 36 % from
  36), and red from "no symmetry says ink" (27 %).
- **A cheap upgrade for D1's labels:** green and red from the production 20's own minimum and maximum, at the same
  cost: green 30.2 % instead of 12.6 %, red 19.7 % instead of 7.9 %.
- **For the planned many-view search on small crops:** score each view by the ink it finds that the production
  reading misses, not by its mean. The union rule above shows that such ink must be weighed against the extra false
  marks.

## Run book

Run on the approach-G box: the items, `../d1_eval`'s D1 checkpoints and soup.

```
DS_ROOT=/workspace/de INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs INK9UM_LAYOUT=all1
CUDA_VISIBLE_DEVICES=0 python tta_more.py infer 0 2 &  CUDA_VISIBLE_DEVICES=1 python tta_more.py infer 1 2
python tta_more.py check      # registration of the new views
python tta_more.py score      # -> $DS_ROOT/tta_more/score.json
python tta_more.py labels     # -> labels.json
python reg_sym.py             # the registration test on the exact views -> reg_sym.json
```
