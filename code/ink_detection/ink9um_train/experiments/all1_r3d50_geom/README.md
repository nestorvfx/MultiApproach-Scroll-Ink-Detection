# Approach D1: D's network and recipe with the geometric, contact and ink augmentations (plan fixed 2026-11-12)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**What D1 is.** Approach D (`../all1_r3d50/README.md`: ResNet3D-50 + 2-D U-Net from the Kinetics encoder, the all1 data,
quotas of 64, A's loss, batch 64, fp16, `--compile`) trained with `INK9UM_GEOM_AUG=default` (`../contact_flatten_aug/`,
round 6: contact, flatten / voxel / thickness scales, oblique, ink contrast, low-pass, depth blur, warps; at most two
strong draws per window). Run `all1-r3d50-geom`: one 60,000-step cosine (1,000 warm-up) annealed to its end, a
checkpoint and online validation (Paris 4 w02) every 5k, on one B200. This plan is fixed before any score, as D's
was.

## Phases

| # | Phase | Where | Done when |
|---|---|---|---|
| 1 | Configs, split checks (`ink9um prod verify`), the trainer's patch index | CPU | both verifies pass; `patch_cache_p256.json` written |
| 2 | Smoke: 1,000 steps, stopped after the 500 checkpoint, resumed by a new container | B200 | loss finite and falling; the augmentation's counts in the log; checkpoints and validation every 100; the resume skips the 501 trained batches; speed, data wait and GPU memory measured; activation checkpointing decided |
| 3 | The run, detached (`launch`), monitored | B200 | `ckpt_060000.pth` written; the B200 container has exited |
| 4 | Secure the artifacts | storage | every checkpoint, the best-validation checkpoint, configs, logs, records, sha256-checked |
| 5 | Evaluation | L40S (48 GB) | the tables below, from cached maps |
| 6 | Report | repo | a section here, rows in METRICS.md §2 and §3 |

**Monitoring during phase 3:** every few minutes, the log's loss and steps/s, each 5k validation (balanced accuracy and
BCE, beside D's table in `../all1_r3d50/README.md`), GPU utilisation and memory (`logs/all1-r3d50-geom_gpu.csv`),
any retry or resume. A run that diverges (loss not finite, validation collapsing) is stopped, not left to spend.

## As run (2026-11-12): the budget and the lean evaluation

- **The run:** one B200; the augmentation is run one batch ahead on a side CUDA stream (`src/ink9um_train/overlap.py`;
  the same batches and random draws). It runs at ~3.3-3.7 steps/s, GPU-bound (90-100 % utilisation).
  The compute budget bounds it: a guard (2.5 h) stops it after the last 5k checkpoint that fits, ~25k. The 60k cosine is kept, so the learning rate at the stop is still about 64 % of its peak,
  as for A-D (stopped at 35-40k of 104k, about 70-80 %). It can be resumed exactly towards 60k from any checkpoint.
- **Backups:** every checkpoint and the run's records are copied off the training machine at 15k and at the stop.
- **The lean evaluation** (only D1 is run; A-E are compared through their recorded numbers on the same
  items, pixels and metric; the full procedure below waits for more credit):
  - `evaluate` (L40S, a time cap): checkpoints 25k, 15k, 20k, 10k, 5k in that order, so a budget stop
    still shows the late trend. Each gets the sentinel's 4-pass inference and its own scores (`sentinel_<step>.json`).
  - `evaluate_score` (CPU): the joint sentinel scores and `ink9um prod d1-lean`, from the cached maps. Per checkpoint it
    reports:
    - ink found at FPR 0.5 % beside D's recorded score, AUC / AP, and false ink next to strokes;
    - the automatic labels at A's and D's fixed thresholds (green and red: found / wrong share);
    - TTA: each single view against the 4-pass.
  - The question it answers: is D1 still improving at 20k-25k, on the ink side or on the no-ink side (red
    labels, false ink)? That decides whether a resume towards 40k-60k is worth its cost.

## Evaluation (phase 5): D's procedure, with D as a paired reference

The metrics are A–E's (`../../../ink_detection_iteration/docs/METRICS.md` §2–§5), on the sentinel's eight held-out items
(Fragment 6, the 0139 / 0814 / 1667 w029 regions, the 0139 / 0814 survey renders, Paris 4 w02 fine and Diamond).
Every map is cached, so nothing is inferred twice.

1. **Online validation**, from the trainer: the 12 rows (5k-60k) beside D's eight (5k-40k).
2. **Checkpoints on the sentinel:** every 5k checkpoint (5k-60k), plus the trainer's best-validation checkpoint. Each is
   read with the 4-pass (plain, in-plane ×0.7, depth ×1.25 with in-plane ×0.8, 180°) and scored as ink found at FPR
   0.5 %, beside D's recorded score at the same step (5k-40k).
3. **Weight averages**, fixed now:
   - planned: 30k-60k (the default: the second half of the schedule), 40k-60k and 50k-60k;
   - the greedy average (Wortsman et al.) over the best five checkpoints, as for A and D (chosen on the same items it
     is scored on; reported as such).
4. **Views:** on the best one or two models from 2-3, a 90° turn and a vertical flip, which with the 4-pass makes six
   views, each in both depth directions.
5. **References on the same items, so every comparison is paired:**
   - A, B, C and D as stored, each with its own production reading. A: `A_ckpt_035000`, plain + 180°. B: `ink9um_all1-p128`
     ckpt 35k, plain + 180°. C: `C_pt1_avg_20k-30k`, 180° + vertical flip. D: `D_greedy_5k-20k-25k`, plain + depth ×1.25
     / in-plane ×0.8 + 180°.
   - E: the mean of their probabilities, from those maps.
   - Stored D must reproduce METRICS.md (0.381 ± 0.034, item by item) before any D1 number is read; A and C must
     reproduce 0.323 and 0.363.
6. **D1's pipeline:** every model × view set (up to four views), ranked by ink found at FPR 0.5 % (8-item mean, paired
   block-bootstrap SE). The pick is the cheapest pipeline within one paired SE of the best (A's rule). It is reported
   beside A-E with METRICS §2's columns: ink found ± SE, AUC / AP, the decoy cut's true FDR at nominal 1 %, false ink
   next to strokes; and §3's per-item row.
7. **Automatic-label thresholds** (C's rule, 0.1 mm fringe, as for D):
   - green and orange are the loosest thresholds at which D1's real errors are no larger a share than A's at 0.75 /
     0.6; red is the loosest at which D1 is at least as pure as A on every item;
   - chosen on all items and checked leaving one scroll out;
   - D1 is also scored at A's, C's and D's thresholds;
   - reported in D's table form (item mean, prize format, other ESRF, Paris 4 w02, pooled; D's script is not in the repo,
     so the breakdown is rewritten and must first reproduce D's published rows).
8. **TTA (tta20):** D1's pick through the 20 forward views on the depth-search items: the production reading, the mean
   of 20, F of 20. It sits beside A-D's stored tta20 scores (D: production 0.3795, mean of 20 0.3555).

**Code to adapt before phase 5** (CPU work during the run):
- `sentinel.py`'s `RUNS` / `WINDOWS` / `DEFAULT` and its final-stop and rule-2 paths know only A-D's runs, and the
  best-validation checkpoint is never scored;
- `approach_d.py` has `RUN = "all1-r3d50"`, and its references are built without `INK9UM_ARCH` (D as a reference needs
  r3d50);
- `depth_search.APPROACHES` needs D1, and its paths need the Volume's.

## Results (2026-11-12)

**The run.** 25,000 steps of the 60k cosine, from the Kinetics encoder, on one B200, stopped by the budget guard after
`ckpt_025000` (2.33 h; 3.3-3.7 steps/s, the GPU 90-100 % busy with the augmentation run one batch ahead). Every 5k
checkpoint, the configs, the sampling audit and the validation history are in the release
(`models/D1_ink9um_all1-r3d50-geom/`: `records/`, `checkpoints/`; 25k complete, to resume).

**Online validation** (the trainer's monitor: Paris 4 w02 fine, threshold 0.5; D's from its record at the same step):

| Step | D1: balanced acc. / BCE | D1: no ink marked / ink missed | D: balanced acc. / BCE | D: no ink marked / ink missed |
|---|---|---|---|---|
| 5k | 0.834 / 0.370 | 4.2 % / 29.0 % | 0.863 / 0.352 | 3.5 % / 23.9 % |
| 10k | 0.894 / 0.382 | 6.6 % / 14.6 % | 0.888 / 0.361 | 3.8 % / 18.4 % |
| 15k | 0.901 / 0.364 | 5.5 % / 14.3 % | 0.912 / 0.350 | 5.9 % / 11.8 % |
| 20k | 0.908 / 0.364 | 6.4 % / 12.0 % | 0.898 / 0.357 | 4.0 % / 16.4 % |
| 25k | 0.901 / **0.341** | 4.6 % / 15.3 % | 0.912 / 0.350 | 6.3 % / 11.3 % |

**The sentinel** (the lean evaluation; `results/d1_lean.md`, `results/d1_lean.json`, `results/sentinel_d1.json`): the
two checkpoints the credit allowed, 15k and 25k, on the eight held-out items with the 4-pass, ink found at FPR 0.5 %
(mean ± block-bootstrap SE), beside D's recorded score at the same step:

| Checkpoint | Ink found | D, same step | AUC / AP | False ink by strokes | Green >= 0.75: found / wrong (real) | Red <= 0.26: found / wrong | Red <= 0.28: found / wrong |
|---|---|---|---|---|---|---|---|
| 15k | 0.301 ± 0.029 | 0.271 | 0.886 / 0.764 | 0.21 % | 34.6 % / 1.70 % (0.65 %) | 14.4 % / 0.35 % | 25.2 % / 0.68 % |
| 25k | **0.333 ± 0.027** | 0.302 | 0.879 / 0.764 | **0.11 %** | 36.8 % / 1.52 % (**0.25 %**) | **35.1 %** / 0.39 % | 44.7 % / 0.80 % |

The labels are pooled over the eight items (found: the share of the class marked; wrong: the share of the marks that
are the other class; real: ink marks farther than 0.1 mm from any labelled ink). Item means: 25k green 24.3 % found /
2.7 % wrong, red <= 0.26 29.5 % / 2.6 %.

Per item (25k; 15k in brackets): Fragment 6 0.246 (0.303), 0139 region 0.273 (0.147), 0814 region 0.376 (0.380), 1667
w029 0.197 (0.200), 0139 survey 0.115 (0.011), 0814 survey 0.354 (0.276), w02 fine 0.613 (0.601), w02 Diamond 0.492
(0.492).

TTA from the same maps (ink found, point estimate): 25k base 0.288, in-plane x0.7 0.271, depth x1.25 / in-plane x0.8
0.292, 180° 0.294, the 4-pass 0.333 (15k: 0.263, 0.256, 0.226, 0.291; 0.301). The 4-pass adds +0.04 over the best
single view.

**Against the recorded approaches** (same items, pixels and metric; unpaired, so differences under ~0.04 are within
noise):

- **D1 25k, one checkpoint, 4-pass: 0.333.**
- D's checkpoints, 4-pass: 0.271 (15k), 0.302 (25k); best 0.311 (5k); 30k-40k 0.263-0.297. D1 is +0.03 above D at both
  steps scored.
- D's planned averages 0.321 / 0.322. D's greedy average (5k + 20k + 25k), 4-pass: 0.356.
- A's chosen 256-px model 0.333 (4-pass, `../all1_r3d50/README.md`).
- The production readings (METRICS.md §2): A 0.323, B 0.279, C 0.363, D 0.381 (greedy average, 3 views), E 0.364.
  D1 is a single checkpoint read with the 4-pass, against averaged models with their own selected readings.
- Labels: on the same pixels, D's pick (its reading, its thresholds) recorded green 32.2 % / 1.18 % (0.33 % real) and
  red <= 0.26 2.7 % / 0.00 %; A green 29.7 % / 1.32 % (0.46 %), red <= 0.28 21.7 % / 0.29 %; C green 27.2 % / 1.21 %
  (0.45 %), red <= 0.27 14.6 % / 0.02 %.
  - D1's green finds more ink with the fewest real errors (0.25 %).
  - D1's red at fixed thresholds finds far more no ink (35-45 %) than any of them, but with more wrong marks
    (0.39-0.80 %). Its own thresholds, by C's rule against A's maps, were not run: that needs A's maps on these pixels.

**What it means.**
- D1 is still improving at 25k, on both sides. From 15k to 25k:
  - ink found rose +0.032;
  - real errors of the green labels fell 0.65 → 0.25 %;
  - the red labels found 14 → 35 % of the no ink at the same purity;
  - false ink next to strokes halved;
  - online BCE fell to its lowest.
- D also rose from 15k to 25k (0.271 → 0.302) and then fell at 30k (0.263). So one more point would show whether D1
  keeps rising where D did not.
- As a single checkpoint, D1 at 25k already matches A's chosen model and is above every single checkpoint and planned
  average of D. It is not yet at the averaged production pipelines of C, D and E.

**Resume (opinion):**
- Worth it: the learning rate is still 64 % of its peak, and both the ink and the no-ink measures were still improving
  at the stop.
- The cheapest informative step is to resume from `ckpt_025000` to 40k: 15k steps, ~1.2 h on a B200, or ~3 h on an
  RTX 5090.
- Then score 30k / 35k / 40k and the greedy average over D1's checkpoints, as D's was (D's greedy gained +0.035 over its
  planned averages). Run the labels' own thresholds by C's rule (with A's maps) before using D1 for automatic labels.
- **Not run for D1: the reading's view search.**
  - D1 was scored only with the fixed 4-pass and each of its single views (the TTA table above).
  - The search that chose the production readings (A: plain + 180°; C: 180° + vertical flip; D: plain + depth ×1.25 +
    180°) was not run. It is step 5 of `../all1_r3d50/README.md`, `ink9um prod approach-d --runs all1-r3d50-geom`:
    - a 90° turn and a vertical flip read on the best models;
    - every set of up to four views screened, the best fully scored;
    - A, B, C and D as stored on the same items, so the comparison is paired;
    - the cheapest reading within one paired SE of the best.
  - The code takes D1's run, but it has been exercised only for D.
  - The sentinel's 20-view TTA screen (`../tta20`, the pipeline's AM / AU / BU / CU / DU panels) was not run for D1
    either.
  - For D, the views mattered: the same greedy model went from 0.356 with the 4-pass to 0.381 with its 3-view reading,
    which drops in-plane ×0.7. In-plane ×0.7 is also D1's weakest single view at 25k (0.271), but D1's subsets were not
    scored.
  - The cached maps were not kept, so this runs after the resume: the sentinel on the new checkpoints,
    then `approach-d`.
  - **Superseded (2026-11-12):** no resume for now, and no more metrics for A-D. D1's evaluation without
    training is `../d1_eval/` (plan fixed before any score). It covers:
    - the checkpoints and their averages;
    - 36 test-time views, including new views for its training's contrast, depth blur and tilt;
    - the reading search with a held-out estimate;
    - D1's own label thresholds against A's recorded purity.

    It runs on one GPU machine.
