# Approach G: the best combination of A-D and D1 (2026-11-13)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**The question:** which combination of the approaches shows the most letters with the fewest wrong marks? This covers:
- weight averages of D and D1 (same network);
- ensembles;
- D1 added to E or F;
- "as much ink as we can, then subtract the no ink".

E and F stay as delivered. G is a separate approach.

## Recommendation

> **Cheapest within noise:** see [`../BEST_READINGS.md`](../BEST_READINGS.md).
> - **Detection:** G1 and G2 beat E clearly but are within noise of D's production (3 passes): +0.009 and
>   +0.006.
> - **Labels:** E's own 9 passes are within noise of them for green; the median of A-D gives the best red.

| | **G1: the median of 100 views** | **G2: A + D, 20 views each** |
|---|---|---|
| What | Each pixel's median over A, B, C, D and D1, each read with tta20's 20 views | The mean of A's and D's 20-view maps |
| Inference passes | 100 (E: 9) | 40 |
| Ink found at FPR 0.5 % (8 items) | 0.388 ± 0.031 | 0.385 ± 0.032 |
| … against E | **+0.022 ± 0.009** | **+0.019 ± 0.009** |
| … against D | +0.009 ± 0.013 | +0.006 ± 0.011 |
| Green at A's purity: found / wrong / real errors | **47.0 %** / 2.34 % / 0.49 % (0.70) | **47.3 %** / 2.76 % / 0.45 % (0.685) |
| … chosen leaving each scroll out | 48.2 % / 2.95 % / 0.60 % | 47.3 % / 2.80 % / 0.47 % |
| Red at A's purity: found / wrong | **40.0 % / 0.19 %** (≤ 0.29) | 36.6 % / 0.21 % (≤ 0.295) |
| … chosen leaving each scroll out | 39.7 % / 0.22 % | 36.6 % / 0.21 % |
| False ink beside the strokes | 0.00094 | **0.00063** (the lowest measured) |

For comparison:
- E: 0.366; green 41.8 % / 2.07 % / 0.39 %; red 38.7 % / 0.25 %.
- A's production (the purity bar): green 30.7 % / 1.44 % / 0.52 %; red 23.2 % / 0.25 %.
- The pipeline's F at ≥ 2 of 5: green 36.5 % / 1.43 % / 0.29 %.

- **G1 is the best overall.** It ties for the most letters, has the most no-ink marked at A's purity, and needs no
  member choice. Its cost is 11× E's inference. Roughly, from D1's 20-view run on the five delivery sheets (9.6 min on
  one RTX 5060 Ti), that is about 50 GPU-minutes for the five sheets, if A-C run at D1's speed.
- **G2 is nearly as good at 40 % of G1's cost.** It finds the same green with the fewest false marks beside the
  strokes, but less red. It needs only A and D.
- **Both beat E clearly on detection** (2.2-2.4 paired SE). Against D, and against each other, they are within noise.
  On 8 items a difference shows only above about 0.02-0.03.
- **Where the gain is:** at the same purity both find about 5 points more green than E, and 16 more than A's
  production. With thresholds chosen leaving each scroll out, the gap to E narrows to 1-2 points (48.2 % and 47.3 %
  against 46.2 %). The detection gain stays.

## Findings

**1. Weight averages of D and D1 fail** (`results/gsoups.json`).
- Every mix scores 0.30-0.32:
  - 25 % D1: 0.302;
  - 50 %: 0.300;
  - 75 %: 0.307;
  - with 20 views: 0.300-0.318.
- That is 0.06-0.08 below D (0.379) and 0.04-0.06 below D1 (0.360), at 3-4 paired SE.
- **Why:** D and D1 have the same architecture but were trained separately. Their weights do not lie in one basin, so
  averaging them gives a worse network. Weight averaging works only along one training run (D1's 20k + 25k, D's 5k +
  20k + 25k).
- **Combine D and D1 by averaging their predictions, not their weights.**

**2. Ensembles (probability means)** (`results/g.json`).
- **Search:** every mean of 1-5 members, in two pools of 31 each:
  - production readings: A, B, C, D, D1;
  - 20-view readings: A20, B20, C20, D20, D1.
- **The top group, all within 0.01 of each other:**

  | Reading | Passes | Ink found |
  |---|---|---|
  | C20 + D20 + D1 | 60 | 0.391 |
  | A20 + C20 + D20 + D1 | 80 | 0.386 |
  | B20 + C20 + D20 + D1 | 80 | 0.386 |
  | A20 + D20 | 40 | 0.385 |
  | C + D + D1 | 25 | 0.384 |
  | D alone | 3 | 0.379 |

  - The selection rule picks D: the cheapest within one paired SE.
- **The selection is unstable.** Choosing on 4 scrolls and scoring on the 5th gives 0.335, because each fold picks a
  different combination. Picking "the best" from 62 candidates on these items overfits.
- **Fixed readings held out** (the same 5 folds):

  | Reading | Held out |
  |---|---|
  | D | 0.379 |
  | E + D1 | 0.372 |
  | E | 0.366 |
  | C | 0.361 |
  | D1 | 0.360 |

  - So G1 and G2 were fixed by their labels and their cost, not by the detection ranking alone.
- **Members alone:** D's production 0.379 is the strongest. D20 (0.355) is below D's own 3 views. D1 (0.360) and C
  (0.361) follow.
- **Twenty views help most in combinations:** D20 alone is below D, but A20 + D20 beats A + D (0.385 vs 0.372).

**3. As much ink as possible, then subtract the no ink** (`union_veto.py`, `results/union_veto.json`).

Tested as a family of rules, scored at the same purity bar as everything else (per group, as pure as A's production):
- **Ink proposed:** a pixel counts as ink where at least k readings say ink (the k-th largest of the readings ≥ t).
  - Pools:
    - the 5 approaches' 20-view means (k = 1 is their union, 5 their intersection);
    - all 100 views (k = 1, 3, 10, 25, 50).
  - Plus three medians that need fewer passes (below).
- **Veto:** proposed pixels are kept only where the 5-approach mean is ≥ s (s from none to 0.60).
- **Red:** where at least k readings are low across the whole ±0.27 mm window.

| Ink proposed by | Passes | t | Green found / wrong / real errors |
|---|---|---|---|
| any 1 of 100 views (the union) | 100 | 0.82 | 4.9 % / 2.01 % / 0.41 % |
| any 1 of the 5 approaches | 100 | 0.78 | 25.5 % / 0.68 % / 0.17 % |
| 2 of 5 | 100 | 0.74 | 40.4 % / 1.36 % / 0.35 % |
| 3 of 5 (their median) | 100 | 0.69 | 46.3 % / 2.42 % / 0.46 % |
| 4 of 5 | 100 | 0.65 | 46.6 % / 2.80 % / 0.42 % |
| 5 of 5 (the intersection) | 100 | 0.60 | 43.2 % / 3.23 % / 0.47 % |
| **50 of 100 (G1, the median)** | 100 | 0.70 | **47.0 % / 2.34 % / 0.49 %** |
| the mean of the 5 | 100 | 0.68 | 45.0 % / 2.38 % / 0.43 % |
| the median of the 5 production readings | 29 | 0.71 | 43.5 % / 1.85 % / 0.41 % |
| the median of A's and D's 40 views | 40 | 0.72 | 43.3 % / 1.96 % / 0.41 % |
| the median of A-D's production readings | 9 | 0.71 | 41.3 % / 1.79 % / 0.38 % |

- **The union does not work.** To stay as pure as A, its threshold must rise to 0.78-0.82, and then it finds only
  5-25 %.
- **The veto never removes anything.** The union's extra false marks sit on the stroke edges, where every approach is
  also high, so no no-ink vote separates them.
- **The best point is in the middle of the family:** the median (50 of 100, or 3-4 of 5).
- **Red: the same pattern.** The middle wins:
  - the median of A-D's production readings: 40.3 % / 0.19 %;
  - the median of 100: 40.0 % / 0.19 %;
  - 4 of 5 low: 39.2 % / 0.20 %;
  - the mean of the 5: 34.7 %;
  - any 1 low: 9.8 %.
- **The median of A-D's production readings** is a free red for E: same passes, 40.3 % against E's 38.7 %.

**Detection of the medians** (`med_detect.py`, `results/med_detect.json`, the same draws):

| Reading | Passes | Ink found | Against E |
|---|---|---|---|
| Median of A's and D's 40 views | 40 | 0.390 | +0.024 ± 0.010 |
| Median of 100 (G1) | 100 | 0.388 | +0.022 ± 0.009 |
| A20 + D20 (G2) | 40 | 0.385 | +0.019 ± 0.009 |
| Mean of the 5 approaches' 20-view means | 100 | 0.380 | +0.014 ± 0.011 |
| D | 3 | 0.379 | +0.013 ± 0.014 |
| Median of the 5 production readings | 29 | 0.374 | +0.008 ± 0.009 |
| E + D1 | 29 | 0.372 | +0.006 ± 0.008 |
| 4 of the 5 approaches | 100 | 0.367 | +0.000 ± 0.007 |
| Median of A-D's production readings | 9 | 0.358 | −0.009 ± 0.007 |

- The median of A's and D's 40 views detects as well as any reading, but its labels are weaker: green 43.3 %, red
  only 18.8 %.

**4. D1 in E or F.**
- **E + D1** (29 passes):
  - detection +0.006 ± 0.008 over E, not significant;
  - green +1.2 points (43.0 % against 41.8 %);
  - red −1.8 points (36.9 % against 38.7 %).
  - Not worth 20 more passes on its own.
- **F with D1:** green at ≥ 3 of 6 is 30.4 %, against 29.9 % at ≥ 3 of 5. At ≥ 2: 36.7 % against 36.5 %.
  - Agreement rules stay pure but find less: F ≥ 3 of 5 marks green with 0.11 % real errors but finds 29.9 %.
  - G1 finds 47 % at A's purity.
- **D1 helps most as one voice among many.** It adds +0.015 in C20 + D20 + D1 (against C20 + D20) and is part of G1's pool. On its own it
  adds little to E or F.

**5. The labels of every leading mean** (C's rule against A's recorded purity, `_labels`; all 8 items, and
thresholds chosen leaving each scroll out).

| Reading | Passes | Thresholds g / o / r | Green found / wrong / real | Held out | Red found / wrong | Held out |
|---|---|---|---|---|---|---|
| A20 + D20 (G2) | 40 | 0.685 / 0.54 / 0.295 | 47.3 % / 2.76 % / 0.45 % | 47.3 % / 0.47 % | 36.6 % / 0.21 % | 36.6 % |
| A20 + C20 + D20 + D1 | 80 | 0.695 / 0.535 / 0.295 | 46.0 % / 2.28 % / 0.46 % | 46.5 % / 0.51 % | 36.3 % / 0.17 % | 34.0 % |
| B20 + C20 + D20 + D1 | 80 | 0.68 / 0.53 / 0.29 | 45.5 % / 2.47 % / 0.49 % | 45.4 % / 0.49 % | 27.8 % / 0.14 % | 27.9 % |
| C20 + D20 + D1 | 60 | 0.715 / 0.555 / 0.285 | 43.6 % / 1.80 % / 0.44 % | 43.7 % / 0.45 % | 31.8 % / 0.14 % | 26.6 % |
| E + D1 | 29 | 0.695 / 0.535 / 0.305 | 43.0 % / 1.95 % / 0.37 % | 47.2 % / 0.44 % | 36.9 % / 0.22 % | 34.7 % |
| C + D + D1 | 25 | 0.72 / 0.56 / 0.285 | 42.8 % / 1.73 % / 0.47 % | 42.9 % / 0.48 % | 31.7 % / 0.18 % | 28.6 % |
| E | 9 | 0.695 / 0.54 / 0.315 | 41.8 % / 2.07 % / 0.39 % | 46.2 % / 0.51 % | 38.7 % / 0.25 % | 35.5 % |
| D | 3 | 0.75 / 0.615 / 0.26 | 32.5 % / 1.26 % / 0.32 % | 32.8 % / 0.43 % | 2.9 % / 0.00 % | 3.3 % |
| D1 | 20 | 0.785 / 0.625 / 0.245 | 17.8 % / 0.39 % / 0.15 % | 19.6 % / 0.72 % | 12.7 % / 0.07 % | 12.7 % |
| D ⊕ D1 50 % | 3 | 0.665 / 0.51 / 0.27 | 20.3 % / 0.77 % / 0.05 % | 20.5 % / 0.46 % | 0.1 % | 1.5 % |

- **"Wrong"** includes the 0.1 mm fringe around the strokes. **"Real"** is wrong beyond it, the bar against A.
- **D marks almost no red at A's purity** (2.9 %). Means with other members fix that.
- Held-out green above the all-items figure (E, E + D1) means looser thresholds on some folds. The held-out real errors
  stay near A's 0.52 %.
- **Two scripts, one bar:** these rows come from approach_g.py's `_labels` (d1_eval's `choose_thresholds`, a 0.005
  grid). The union / median rules come from union_veto.py (a 0.01 grid).

## Caveats

- **The items:** 8 items from 5 scrolls (six ESRF items, Paris 4 w02). A paired difference shows only above about
  0.02-0.03; the top group's differences are smaller.
- **G1 and G2 were judged on the items they are reported on.** The scroll-out rows estimate how much that flatters
  them. G2's labels hold up. G1's held-out row is the whole union / median procedure, which picks different rules on
  some folds.
- **Not yet tested on the PHerc0211 sheets.** The thresholds are calibrated on the sentinel items' own scale. A
  fine-tuned member (iteration 5) moves that scale, as D1's fine-tune showed on the PHerc0211 sheets (`../d1_eval`), so
  thresholds would need re-choosing.

## Files and how it ran

On two RTX 5060 Ti (wall times from this run), on the items of `../depth_search/` with A-D's recorded 20-view maps
(`../tta20/`) and D's production average rebuilt from its checkpoints:

1. `python approach_g.py infer d1`: D1's 20 views on the items (16 min).
2. `python approach_g.py check_d`: the rebuilt D against D's recorded maps (max difference 0.0007).
3. `SOUPS=S50 python approach_g.py infer soups`, then `SOUPS=S25,S75`: the D ⊕ D1 weight averages (17 + 29 min).
4. `python approach_g.py score` → `g.json`: the combination search, labels and F-style agreement (about 22 min).
   `NO_SOUPS=1 G_TAG=_nosoups` runs it without the averages.
5. `python approach_g.py soups` → `gsoups.json`: the averages alone (1 min).
6. `python union_veto.py` → `union_veto.json`: the rule family, both GPUs in parallel (about 2.5 min).
7. `python med_detect.py` → `med_detect.json`: detection of the medians (about 2 min).

Environment for every step:
`DS_ROOT=$WORKSPACE/de INK9UM_DATA=$WORKSPACE/de/data INK9UM_RUNS=$WORKSPACE/de/runs INK9UM_LAYOUT=all1`.
