# all1-r3d50: the PHerc. 1667 network trained like A (2026-10-11)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**What this is.** The official PHerc. 1667 ink network (ResNet3D-50 encoder + 2-D U-Net decoder,
`scrollprize/PHerc.1667-iteration-*`, MIT) trained on exactly the data, batches, augmentation and schedule of our
256-px refit `all1-w256` (pipeline A, `../all1_refit/README.md`). Only the network and its own settings differ. It was run
(2026-10-11) to see whether a very different network, trained the same way, finds the same ink as A and C.

**Why at the native ~9.6 um window.** The official network was trained at 2.4 um on 614 um windows. Read on our
9.36 um scans, resampled to 2.4 um, it finds nothing (`../../../ink_detection_iteration`, experiments
`r3d50_1667_*` of PHerc0211_Custom). Trained there from its Kinetics weights on automatic labels, its loss did not move
(0.70 -> 0.67 in 3,099 steps). At the native resolution, with A's 2.4 mm window, it learned (0.62 -> 0.42). So this
run uses A's window: 17 x 256 x 256 at 9.6 um.

## The run

| | all1-w256 (A) | all1-r3d50 |
|---|---|---|
| Network | `vesuvius_unet_3d_stem_2d` (the official 9 um recipe) | ResNet3D-50 + 2-D U-Net, each encoder stage max-pooled over depth (`src/ink9um_train/r3d.py`) |
| Start | random weights | the encoder from Hara, Kataoka & Satoh's `r3d50_KM_200ep.pth` (Kinetics-700 + Moments in Time, MIT; conv1's RGB weights summed; sha256 6e723bed…f8cef2), a fresh decoder |
| Optimiser | SGD 0.01, weight decay 3e-5 | AdamW 3e-4, weight decay 0.01 (the 1667 recipe) |
| Everything else | the all1 data (60 datasets), quotas of 64, the GPU augmentation, A's loss, cosine over 104,167 steps with 1,000 warm-up, checkpoints and online validation (Paris 4 w02) every 5k, fp16, `--compile` | identical |
| Batch | 64 in one pass | 64 in one pass, with activation checkpointing per residual block (`--r3d-checkpoint`: 25.4 GiB on an RTX 5090) |
| Speed | 2.6 steps/s (RTX 4090) | 1.54 steps/s (RTX 5090): 10k ~1 h 50 min, 40k ~7.2 h |

- **The data are A's.** Rebuilt on the training machine from the prepared data with
  `ink9um prod all1-data`. One build step re-checks the registration of Paris 4 w07's Diamond render against a
  referee model, prod1-w256, which was no longer stored after 2026-10-02. Its recorded result (AUC 0.815, shift
  (−1, 0), trains) was applied as recorded. `ink9um prod verify` passes, and the training config lists the same 60
  datasets as A's (A's records: the release's `models/A_ink9um_all1-w256/records/`).
- **How the network enters the official trainer.** It is patched in without changing the trainer:
  - `r3d.install()` replaces `make_model` for the trainer and for inference (`configure_model`) when `INK9UM_ARCH=r3d50`.
  - The trainer's He initialisation is skipped, so the Kinetics encoder and the default decoder stay.
  - The network returns its quarter-resolution logits as `{"ink": ...}`. The trainer takes the label to that size, and
    inference restores it with the official `logits_to_probabilities`.
- **Commands** (`source scripts/env_all1.sh`; `INK9UM_CPU_BUDGET=12` on a 64 GB container: with 20 + 20 loader workers
  the first validation was OOM-killed):

```bash
ink9um prod config --run all1-r3d50 --patch 256 --arch r3d50 --r3d-checkpoint --r3d-init <r3d50_KM_200ep.pth>
ink9um prod verify --run all1-r3d50
ink9um prod train --run all1-r3d50 --patch 256 --compile --arch r3d50 --r3d-checkpoint --r3d-init <pth> --stop-at 10000
ink9um prod sentinel --name r3d --runs all1-r3d50          # INK9UM_ARCH=r3d50 in the environment
ink9um prod train ... --resume runs/all1-r3d50/ckpt_010000.pth --stop-at 25000   # exact resume, as A was run
```

## How it is judged

The plan was fixed before any score. Every checkpoint (every 5k) is scored on A's eight held-out sentinel items, with
A's pixels, 4-pass reading and metric (ink found at FPR 0.5 %). Each score sits beside A's recorded score at the same
step (`../all1_refit/README.md` §4.1: mean over 8 items 0.218 at 5k, 0.255 at 10k, 0.273 at 15k, 0.309 at 20k, 0.298
at 25k; the chosen 256-px model 0.333). A's checkpoints 5k–30k are not stored, so this comparison is unpaired.

The run stops at 10k for the first scoring, then at 25k, then at 40k, as A was run. If it is clearly below A at 10k–15k
and not closing, it stops there.

## Evaluation after 40k: candidate approach D (fixed 2026-10-11, before any score; the author's choices)

Only if the run is comparable to A or better. The budget is under 1.5 h of compute, preferably under 1 h. All
inference is cached, so nothing is inferred twice. The metrics are A's, B's and C's
(`../../../ink_detection_iteration/docs/METRICS.md` §2–§5).

1. **Checkpoints:** every checkpoint 5k–40k on the eight sentinel items with the 4-pass (plain, in-plane ×0.7,
   depth ×1.25 with in-plane ×0.8, 180°), beside A's recorded numbers at the same steps. 5k–25k are scored at the
   stops.
2. **Weight averages:**
   - the planned 15k–40k (the default), 20k–40k and 25k–40k;
   - the greedy average (Wortsman et al.) over the best 5 checkpoints.
   - The early windows are not scored: they lost every time for A.
3. **Views:** on the best one or two models of 1–2, two more views: a 90° turn (A's best 2-view reading) and a
   vertical flip (C's view). Together with the 4-pass views that is six views, each in both depth directions.
4. **A and C as stored, on the same items:** each with its own two views (A: plain + 180°; C: 180° + vertical flip).
   This makes D's comparison paired.
5. **D's pipeline:** every reading of D's models × views is ranked from the cache by ink found at FPR 0.5 % (the mean
   over the 8 items, paired block-bootstrap SE). The pick is **the cheapest pipeline within one paired SE of the best**
   (A's rule; cost = views, each one inference per depth direction).
   - D alone, no ensembles with A or C.
   - The pick is reported beside A and C with the same columns: ink found ± SE, AUC / AP, the decoy cut's true FDR at
     nominal 1 %, false ink next to strokes.
6. **D's automatic-label thresholds** (C's label study rule, `c_thresholds.py` in the git mirror at
   `ink_detection_iteration/results/label_study/`):
   - Rules: ink = the probability smoothed 0.05 mm at or above t; no ink = the maximum within ±0.27 mm at or below t.
     Each threshold is swept per item in steps of 0.005.
   - **Green and orange:** the loosest thresholds at which D's real errors are no larger a share than A's at 0.75 / 0.6,
     on the six ESRF items and on Paris 4 w02. A real error is a wrong mark farther than **0.1 mm** from any labelled
     stroke; nearer marks are fringe and not penalised (C's rule).
   - **Red:** the loosest threshold at which D is at least as pure as A on every item.
   - Chosen on all items, and checked leaving one scroll out.
   - D is also scored at A's and C's thresholds, so it is known whether one of those sets applies as it is.

The output is a section here and a row in METRICS.md, ready for D to join the iteration pipeline if the author adopts it.

## Results

**Online validation** (the trainer's own monitor: Paris 4 w02 fine, threshold 0.5; A's from
`../all1_refit/README.md` §2):

| Step | A: balanced acc. / BCE | D: balanced acc. / BCE |
|---|---|---|
| 5k | 0.760 / 0.497 | 0.863 / 0.352 |
| 10k | 0.859 / 0.426 | 0.889 / 0.361 |
| 15k | 0.852 / 0.406 | 0.912 / 0.350 |
| 20k | 0.887 / 0.392 | 0.898 / 0.357 |
| 25k | 0.892 / 0.380 | 0.912 / 0.350 |
| 30k | 0.880 / 0.383 | 0.913 / 0.356 |
| 35k | (not recorded) | 0.900 / 0.343 |
| 40k | (not recorded) | 0.910 / 0.344 |

**The sentinel** (ink found at FPR 0.5 %, 4-pass, mean over the 8 items ± block-bootstrap SE; A's at the same step
from `../all1_refit/README.md` §4, unpaired; `runs/sentinel/r3d/sentinel.md` on the box and in the model folder):

| Model | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | w02 fine | w02 Diamond | mean (8) | A, same model |
|---|---|---|---|---|---|---|---|---|---|---|
| ckpt 5k | 0.261 | 0.144 | 0.445 | 0.154 | 0.147 | 0.428 | 0.521 | 0.390 | 0.311 ± 0.028 | 0.218 |
| ckpt 10k | 0.231 | 0.038 | 0.354 | 0.176 | 0.004 | 0.357 | 0.583 | 0.495 | 0.280 ± 0.027 | 0.255 |
| ckpt 15k | 0.213 | 0.121 | 0.240 | 0.088 | 0.104 | 0.275 | 0.630 | 0.494 | 0.271 ± 0.027 | 0.273 |
| ckpt 20k | 0.209 | 0.114 | 0.397 | 0.171 | 0.042 | 0.338 | 0.612 | 0.476 | 0.295 ± 0.027 | 0.309 |
| ckpt 25k | 0.239 | 0.052 | 0.409 | 0.173 | 0.083 | 0.394 | 0.586 | 0.477 | 0.302 ± 0.027 | 0.298 |
| ckpt 30k | 0.190 | 0.073 | 0.320 | 0.105 | 0.096 | 0.249 | 0.600 | 0.475 | 0.263 ± 0.025 | 0.313 |
| ckpt 35k | 0.218 | 0.056 | 0.384 | 0.127 | 0.050 | 0.322 | 0.618 | 0.500 | 0.284 ± 0.026 | 0.320 |
| ckpt 40k | 0.205 | 0.163 | 0.387 | 0.161 | 0.054 | 0.290 | 0.605 | 0.514 | 0.297 ± 0.027 | 0.310 |
| average 15k–40k (planned) | 0.237 | 0.159 | 0.406 | 0.121 | 0.182 | 0.319 | 0.629 | 0.516 | 0.321 ± 0.028 | 0.318 |
| average 20k–40k | 0.246 | 0.161 | 0.387 | 0.110 | 0.172 | 0.365 | 0.627 | 0.511 | 0.322 ± 0.027 | 0.323 |
| average 25k–40k | 0.237 | 0.139 | 0.370 | 0.120 | 0.063 | 0.379 | 0.621 | 0.511 | 0.305 ± 0.025 | – |
| greedy average 5k + 10k (10k pass) | 0.261 | 0.149 | 0.432 | 0.153 | 0.181 | 0.411 | 0.555 | 0.464 | 0.326 ± 0.030 | – |
| **greedy average 5k + 20k + 25k** | 0.251 | 0.218 | 0.453 | 0.169 | 0.277 | 0.396 | 0.590 | 0.492 | **0.356 ± 0.031** | 0.333 (20k + 30k + 35k) |

- **Single checkpoints:** D is level with A at 15k–25k and below it at 30k–40k (0.263–0.297 against 0.310–0.320).
  It is stronger on the 0814 items and on Paris 4 w02, and weaker on Fragment 6 and the PHerc0139 items. Its
  checkpoints swing more from one to the next than A's: the learning rate is still 2.1e-4 at 40k (AdamW at 3e-4).
- **The averages planned before any score tie A's:** 15k–40k 0.321 against 0.318, 20k–40k 0.322 against 0.323.
- **The greedy average (Wortsman et al.)** grows from the best checkpoint as long as the mean over the eight items
  rises. It kept 5k, 25k and 20k: +0.035 ± 0.013 over the planned average. Like A's greedy average, it is chosen on the
  same items it is scored on. Its gain sits mostly on the two PHerc0139 items (survey 0.277, region 0.218 against
  ≤ 0.18 and ≤ 0.16 for any single checkpoint).

### Candidate approach D (the evaluation, steps 3–6; `runs/approach_d/r3d/approach_d.{md,json}`, 9 min)

- **Views:** the two best models by the 4-pass (the 5k + 20k + 25k and 5k + 10k greedy averages) were also read with a
  90° turn and a vertical flip. Each of D's 13 models, with every set of up to four views, was screened, and the best
  were fully scored (43 pipelines, plus A and C as stored).
- **The pick** is the cheapest within one paired SE of the best: **the greedy average 5k + 20k + 25k, read plain + depth
  ×1.25 with in-plane ×0.8 + 180° turn (3 views, each forward and depth-reversed).**
  - The best was the same model with a fourth view (+ vertical flip): 0.381, the same within 0.000 ± 0.003.
  - No 2-view reading was within one SE: the best one, depth ×1.25 + 180°, was 0.368, −0.012 ± 0.007.

| Pipeline | Views | Ink found at FPR 0.5 % | Paired vs D | AUC | AP | True FDR at the nominal 1 % decoy cut | False ink next to strokes |
|---|---|---|---|---|---|---|---|
| **D: greedy 5k + 20k + 25k** | plain, depth ×1.25 / in-plane ×0.8, 180° | **0.381 ± 0.034** | – | 0.896 | 0.780 | 9.1 % | 0.09 % |
| C as stored | 180°, vertical flip | 0.363 ± 0.029 | −0.018 ± 0.021 | 0.903 | 0.798 | 3.0 % | 0.14 % |
| A as stored | plain, 180° | 0.323 ± 0.029 | −0.058 ± 0.024 | 0.905 | 0.798 | 4.7 % | 0.16 % |

Per item (D / C / A): Fragment 6 0.268 / 0.320 / 0.364; 0139 region 0.317 / 0.212 / 0.220; 0814 region 0.452 /
0.368 / 0.221; 1667 w029 0.178 / 0.277 / 0.168; 0139 survey 0.278 / 0.312 / 0.251; 0814 survey 0.408 / 0.399 /
0.324; w02 fine 0.634 / 0.615 / 0.590; w02 Diamond 0.510 / 0.400 / 0.445.

- **At the strict end (FPR 0.5 %) D finds the most ink:** 2.4 SE more than A, and level with C.
- **Over the whole range A and C rank a little better** (AUC 0.905 / 0.903 against 0.896; AP 0.798 against 0.780).
- **D's label-free cut is less reliable:** at the nominal 1 % its true FDR is 9.1 % (A 4.7 %, C 3.0 %).
- **D's strokes are the crispest** (false ink next to strokes 0.09 %).
- **D and C have different strengths:** D is stronger on the 0814 items, the 0139 region and Paris 4's Diamond
  render; C on Fragment 6, the 1667 region and the 0139 survey.

### D's automatic-label thresholds (step 6: C's rule, 0.1 mm fringe)

**D's thresholds: green ≥ 0.75, orange ≥ 0.615, red ≤ 0.26** (A: 0.75 / 0.6 / 0.28; C: 0.765 / 0.665 / 0.27).

Found / wrong at each approach's own thresholds, on the same pixels for D, A and C (the sentinel's scored pixels):
- the mean of the items' shares, with the worst item's wrong share in brackets;
- the last column pools all pixels, with the share of real errors (beyond the 0.1 mm fringe) in brackets.

The script is `/workspace/logs/d_labels_metrics.py`, output `runs/approach_d/r3d/labels_metrics_basis.json`.

| Tier | Approach | Mean of the 8 items | Prize format (2 survey renders) | Other ESRF (Fragment 6, 3 regions) | Paris 4 w02 (fine, Diamond) | Pooled: found / wrong (real) |
|---|---|---|---|---|---|---|
| Green | **D ≥ 0.75** | 20.9 % / 2.35 % (11.55 %) | 11.8 % / 0.00 % | 16.3 % / 4.34 % | 39.1 % / 0.72 % | 32.2 % / 1.18 % (0.33 %) |
| Green | A ≥ 0.75 | 26.0 % / 3.95 % (9.05 %) | 22.5 % / 1.55 % | 23.1 % / 6.76 % | 35.1 % / 0.71 % | 29.7 % / 1.32 % (0.46 %) |
| Green | C ≥ 0.765 | 25.6 % / 3.14 % (10.88 %) | 29.1 % / 2.93 % | 20.6 % / 4.36 % | 31.9 % / 0.89 % | 27.2 % / 1.21 % (0.45 %) |
| Orange | **D ≥ 0.615** | 47.0 % / 13.36 % (26.06 %) | 38.1 % / 11.47 % | 38.0 % / 16.38 % | 73.9 % / 9.23 % | 64.5 % / 10.37 % (2.80 %) |
| Orange | A ≥ 0.6 | 52.1 % / 15.70 % (25.18 %) | 44.1 % / 15.05 % | 48.6 % / 19.51 % | 66.9 % / 8.73 % | 60.8 % / 10.27 % (3.79 %) |
| Orange | C ≥ 0.665 | 49.9 % / 13.30 % (26.57 %) | 44.2 % / 13.62 % | 46.2 % / 16.56 % | 62.9 % / 6.47 % | 57.5 % / 8.28 % (3.32 %) |
| Red | **D ≤ 0.26** | 6.8 % / 0.00 % (0.00 %) | 6.6 % / 0.00 % | 8.6 % / 0.00 % | 3.6 % / 0.00 % | 2.7 % / 0.00 % |
| Red | A ≤ 0.28 | 16.9 % / 0.18 % (1.04 %) | 9.6 % / 0.00 % | 17.1 % / 0.09 % | 23.7 % / 0.53 % | 21.7 % / 0.29 % |
| Red | C ≤ 0.27 | 14.7 % / 0.10 % (0.67 %) | 7.9 % / 0.00 % | 17.2 % / 0.17 % | 16.7 % / 0.06 % | 14.6 % / 0.02 % |

- **Green and orange: sparser but purer on the ESRF items, more on Paris 4.**
  - On the two survey renders, the prize scans' own format, D's green finds about half of A's ink (11.8 % against
    22.5 %), with no wrong mark.
  - On the other ESRF items: 16.3 % against 23.1 %, 4.3 % wrong against 6.8 %.
  - On Paris 4 w02 D finds more at the same purity (39.1 % against 35.1 %).
  - Pooled over pixels, Paris 4's large items weigh most, so there D appears to find more (32.2 % against 29.7 %).
  - The rule (real errors per group no larger a share than A's) lands green at A's own 0.75.
- **Leaving one scroll out** moves the thresholds little: green 0.74–0.785, orange 0.585–0.64, red 0.26–0.265.
- **Red is what D cannot match.** The rule needs D's no ink at least as pure as A's on every item. On five of the eight
  items A's red marks no labelled ink at all. The binding item is the 1667 region: there D at 0.265 already marks
  labelled ink as no ink (at A's 0.28, 2.1 % of its marks), so red stops at 0.26 and finds only 2.7 % of the no ink.
  - Pooled instead of item by item, the same purity is reached at 0.27: 14.3 % found, 0.22 % wrong. That is a
    diagnostic, not the rule.
  - **In practice, D's automatic no ink adds little.** Its green is pure but marks less on the ESRF items than A's.
- **A's row here differs from METRICS.md §5.1** (green 26.0 % / 3.95 % against 24.0 % / 1.13 %): §5.1 came from the
  label study's own pipeline and scored pixels. Only the rows of this table compare directly.
- **A and C as stored reproduce METRICS.md exactly** (0.323 ± 0.029 and 0.363 ± 0.029, item by item). The method was
  first rehearsed at the 25k stop.
