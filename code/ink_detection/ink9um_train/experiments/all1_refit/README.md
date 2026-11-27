# all1 refit: the production models trained on all the data (phase 2)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**What this is.** The final 9 µm ink models for reading the prize scrolls. Phase 1 (`../prod1_w256/README.md`)
compared a 128-px and a 256-px input window on the same data, holding out a validation object and test items. Phase 2
retrains both windows on almost every label we have. A small sentinel set is held out to score them. Phase 1 is
complete and is not changed here.

**Goal.** One model per window, the best way to read with them (single model or both; which test-time views), and
what goes to Hugging Face. Then the prize scrolls.

## 1. Data (both runs, identical): the `all1` layout

Built by `ink9um prod all1-data` (`src/ink9um_train/production_all.py`). Each run's split is checked before it
trains (`ink9um prod verify` → `runs/<run>/data_check.json`).

**Held out, never trained (the sentinel, ~9 cm², ~4 % of the labelled papyrus):**

| Item | Area | Why it is held out |
|---|---|---|
| Official regions: PHerc0139 w016, PHerc0814 46527, PHerc1667 w029 (fine), and the coarse versions of the first two | 0.66 cm² (fine) | the only held-out ESRF scroll data, the prize scans' source; comparable with the official models |
| Fragment 6 | 3.9 cm² | the largest object no model trained on |
| Paris 4 w02, fine and Diamond render | 4.4 cm² | the author's quality surface: detection on a Diamond scan, not guessing |

The held-out areas are cut from training with a 2 mm gap. The same-papyrus guard also removes their papyrus where
another segment traces it again; for w02 it removed 11.195 mm² of Paris 4 w01 (121,475 px) and the same papyrus in
w01's Diamond render (187,982 px), the run's record `ink9um_run.json` → `splits.same_papyrus_guard_sentinel`.

**Trains:**
- the official ink_9um corpus (29 representations);
- PHerc0841 ×3, 0009B and 0500P2, fine (official S3 labels);
- Fragments 1–5;
- 10 official coarse renders of labelled surfaces: 0009B (8.64 µm); 0841 ×3, 0814, 0139 w016 / w017 / w029 / w043 and
  0500P2 (9.36 µm);
- 11 Diamond 7.91 µm renders: 1667 w013 / w018 / w023 / w031; Paris 4 w00 / w01 / w03 / w05 / w06 / w07 / w09.

Compared with phase 1, this adds:
- 0500P2, which was phase 1's validation object;
- the 0009B / 0841 test blocks;
- Paris 4 w01 / w03 / w05 / w06 / w07. Phase 1 left these out on a visibility floor (r1's model-check AUC
  0.63–0.74). w07 trains after a registration re-check with prod1-w256 as referee: AUC 0.815 at the stored labels,
  shift (−1, 0).

Not built: the Diamond renders of 1667 w028 / w029, which touch the held-out w029 region.

| Group | Quota (of 64) | Supervised area |
|---|---|---|
| 0139 | 20 | 13.2 cm² |
| 1667 | 14 | 48.7 cm² |
| Paris 4 | 7 | 157.2 cm² (7 fine + 7 Diamond) |
| 0814 | 2 | 0.7 cm² |
| Fragments 1–5 | 6 | 23.0 cm² |
| 0841 | 5 | 6.8 cm² |
| 0009B | 6 | 5.1 cm² |
| 0500P2 | 4 | 4.5 cm² |

## 2. The runs

| | all1-w256 | all1-p128 |
|---|---|---|
| Window | 17 × 256 × 256 px (2.46 mm) | 17 × 128 × 128 px (1.23 mm) |
| Recipe | prod1's: aligned21_hybrid_3d2d, batch 64, a cosine over 104,167 steps stopped early; augmentation on the GPU; `--compile` | the same |
| GPU, speed | RTX 4090, 2.6 steps/s | RTX 4090, ~6.2 steps/s |
| Trained | 0 → 25k (2026-10-01 23:35 → 10-02 02:20 UTC), scored; resumed 25k → 40k (from 03:35) | 0 → 40k (01:01 → 02:55), scored; resumed 40k → 60k (from 04:44) |
| Planned model | the average of 15k–40k (first planned 10k–25k) | the average of 30k–60k (first planned 20k–40k) |

- **Same data on both boxes.** The tree was built on B and copied to D. Training started only after all 667,422
  files (md5) and 481 folders compared equal.
- **Resuming is exact.** The model, optimizer, schedule and step are restored, and the batch sampler continues where
  it stopped. Re-validating the restored 25k model gave its original numbers to the third decimal.
- **Why each run was extended:** the first scoring showed later checkpoints still gaining (Results). Each extension
  was the author's decision. Both new planned windows were fixed before any score past the first stop.

**Online validation** (the trainer's own monitor: Paris 4 w02 fine, threshold 0.5; not used for any choice):

| Step | 256 px: balanced acc. / BCE | 128 px: balanced acc. / BCE |
|---|---|---|
| 5k | 0.760 / 0.497 | 0.594 / 0.616 |
| 10k | 0.859 / 0.426 | 0.732 / 0.547 |
| 15k | 0.852 / 0.406 | 0.719 / 0.519 |
| 20k | 0.887 / 0.392 | 0.802 / 0.471 |
| 25k | 0.892 / 0.380 | 0.835 / 0.456 |
| 30k | 0.880 / 0.383 | 0.816 / 0.470 |
| 35k | | 0.862 / 0.425 |
| 40k | | 0.848 / 0.421 |

## 3. How the models are scored (`ink9um prod sentinel`, `src/ink9um_train/sentinel.py`)

**Items** (all eight held out from both runs):
- **Six shared with phase 1:** Fragment 6; the three official regions (fine); the coarse 0139 w016 and 0814 46527.
  Their pixels and bootstrap draws are phase 1's, so phase 1's numbers compare directly. Re-scoring phase 1's cached
  maps here reproduced its stored numbers exactly.
- **Paris 4 w02, fine and Diamond:** the whole supervision.
  - 1.4 of the Diamond render's 7.0 Mpx of labels have no CT data and are not scored.
  - Each render is cut into crops with 512 px of context; inference covers the labels dilated by 8 px. Every scored
    pixel gets the prediction a whole-surface run would give.

**The metrics:**

| Metric | What it measures |
|---|---|
| **Ink found at FPR 0.5 %** (the deciding score) | The threshold is set so that 0.5 % of the true no-ink pixels are marked as ink; then the share of the real ink above it. Every model gets the same false-ink budget. A model that smears ink into blank papyrus spends that budget and finds less real ink. |
| AUC | Both error kinds over all thresholds: the chance that an ink pixel scores above a no-ink pixel. |
| AP | Precision over all recall levels: how much of what is marked is really ink. |
| True FDR at the decoy cut | The label-free threshold used on prize sheets (the depth-reversed reading as a null). Whether its nominal false-discovery rate holds on labelled data. |
| False ink next to strokes | Of the no-ink pixels 0.1–0.5 mm from labelled ink, the share marked as ink at the FPR-0.5 % threshold. Low values mean strokes do not bleed into the papyrus between them. |

- The summary is the mean over the items.
- The SE comes from a 1 mm block bootstrap with fixed per-item draws, so two models are compared pairwise.
- Every number is read with the **4-pass**, phase 1's reading: the mean of pooled ranks over the plain render, in-plane
  ×0.7, depth ×1.25 with in-plane ×0.8, and a 180° turn. Which reading is best for these models is tested separately
  (§5).

**Candidates per run:**
- every checkpoint (every 5k);
- uniform weight averages over windows;
- the greedy average (Wortsman et al. 2022). Its members are chosen from the cached checkpoint predictions; their
  weight average is then inferred and scored like the rest.

**Rules, fixed before the results:**
1. **A run's model** is its planned average, unless another candidate's mean over the eight items is higher by more
   than 2 paired SE. The sentinel is small, so only a clear margin counts.
2. **The production reading** is the ensemble of the two models (the mean of their ranks) if its mean is at least each
   model's. The production cut is the largest nominal decoy FDR (1, 2, 5, 10 %) whose true FDR, averaged over the
   items, is at most 5 %.
3. **Phase 1 on Hugging Face** is replaced per window only if the refit's mean over the six shared items is higher
   (Paris 4 w02 is excluded: phase 1 trained on its fine render). A difference within its SE is a tie. Deletion
   cannot be undone, so on a tie the author decides.

**Speed.**
- Each model is inferred once and its maps are cached. A later pass reuses them.
- Scores are computed in a parallel worker pool; a check reproduced 88 earlier scores exactly.
- Box D runs up to three 128-px inference jobs at once.
- The halo ratio of phase 1's probes is not used: at this threshold its far false-positive rate is often zero, so it
  swings from ~1 to thousands. Its numerator is reported instead, as false ink next to strokes.

## 4. Results

### 4.1 all1-w256 at 25k (`runs/sentinel/all1/sentinel_25k.*`)

Ink found at FPR 0.5 %, 4-pass:

| 256 px | Frag. 6 | 0139 region | 0814 region | 1667 w029 region | 0139 coarse | 0814 coarse | w02 fine | w02 Diamond | mean (8) | mean (6 shared) |
|---|---|---|---|---|---|---|---|---|---|---|
| ckpt 5k | 0.180 | 0.161 | 0.414 | 0.081 | 0.224 | 0.213 | 0.298 | 0.173 | 0.218 | 0.212 |
| ckpt 10k | 0.208 | 0.215 | 0.414 | 0.078 | 0.125 | 0.230 | 0.435 | 0.331 | 0.255 | 0.212 |
| ckpt 15k | 0.242 | 0.182 | 0.398 | 0.070 | 0.140 | 0.332 | 0.463 | 0.358 | 0.273 | 0.228 |
| ckpt 20k | 0.274 | 0.168 | 0.438 | 0.064 | 0.221 | 0.367 | 0.536 | 0.402 | 0.309 | 0.255 |
| ckpt 25k | 0.309 | 0.101 | 0.381 | 0.127 | 0.206 | 0.271 | 0.577 | 0.415 | 0.298 | 0.233 |
| average 10k–25k (planned) | 0.274 | 0.137 | 0.365 | 0.088 | 0.137 | 0.291 | 0.534 | 0.390 | 0.277 | 0.216 |
| average 5k–25k | 0.271 | 0.152 | 0.397 | 0.070 | 0.093 | 0.273 | 0.476 | 0.365 | 0.262 | 0.209 |
| **average 15k–25k (rule 1)** | 0.291 | 0.226 | 0.364 | 0.113 | 0.204 | 0.319 | 0.556 | 0.409 | **0.310 ± 0.030** | 0.253 ± 0.038 |
| *prod1-w256 (phase 1)* | 0.327 | 0.072 | 0.395 | 0.215 | 0.054 | 0.390 | – | – | – | 0.242 ± 0.037 |
| *prod1 (phase 1, stored)* | 0.267 | 0.132 | 0.365 | 0.118 | 0.246 | 0.334 | – | – | – | 0.244 ± 0.037 |
| *official early averages 42 / 43* | 0.098 / 0.130 | 0.108 / 0.138 | 0.377 / 0.390 | 0.203 / 0.232 | 0.138 / 0.141 | 0.339 / 0.357 | – | – | – | 0.210 / 0.231 |
| *r1 (95k steps)* | 0.359 † | 0.181 | 0.293 | 0.458 † | 0.232 | 0.343 | – | – | – | 0.311 |

† Not fair:
- r1's Fragment 6: its checkpoint was picked on Fragment 6.
- r1's 1667 w029: r1 trained on 1667 w028, whose labels trace the same papyrus as the w029 region. Phase 1 and the
  refits removed that overlap (the same-papyrus guard, 10.17 mm²).

**Reading:**
- **Rule 1:** 15k–25k beat the planned 10k–25k by +0.033 ± 0.011 (3 SE). The greedy average kept only 20k.
- **Against prod1-w256:** +0.011 ± 0.026, paired: a tie (prod1-w256 is ahead on 4 of the 6 items).
- **Later was better:** the mean rose to 20k, and the later window won. Fragment 6 rose steadily (0.180 → 0.309). The
  Paris 4 w02 gains are partly same-scroll learning, because Paris 4 is the largest training group.
- **False ink next to strokes:** 0.0–0.5 % for every model, the same as or below the 0.5 % overall rate. Strokes do
  not bleed.
- **Decision:** the run was resumed to 40k.

### 4.2 all1-p128 at 40k (`runs/sentinel/all1/sentinel_p128_40k.*` on box D)

| 128 px | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k |
|---|---|---|---|---|---|---|---|---|
| mean (8) | 0.101 | 0.183 | 0.217 | 0.241 | 0.251 | 0.268 | 0.279 | 0.261 |
| mean (6 shared) | 0.127 | 0.177 | 0.209 | 0.213 | 0.204 | 0.233 | 0.225 | 0.201 |
| Fragment 6 | 0.119 | 0.158 | 0.184 | 0.206 | 0.240 | 0.245 | 0.265 | 0.277 |
| Fragment 6 AUC | 0.825 | 0.854 | 0.892 | 0.896 | 0.891 | 0.903 | 0.902 | 0.913 |
| w02 fine | 0.039 | 0.242 | 0.286 | 0.383 | 0.473 | 0.446 | 0.528 | 0.542 |

| Average | mean (8) | mean (6 shared) |
|---|---|---|
| 20k–40k (planned) | 0.264 ± 0.029 | 0.210 |
| 10k–40k | 0.242 | 0.199 |
| 30k–40k | 0.273 | 0.218 |
| **greedy: 30k + 35k (rule 1)** | **0.288 ± 0.028** | 0.241 ± 0.037 |
| *prod1 (phase 1, stored)* | – | 0.244 ± 0.037 |

**Reading:**
- **Rule 1:** the greedy average beat the plan by +0.024 ± 0.009 (2.8 SE).
- **Against prod1:** −0.003 ± 0.052, a tie.
- **Not yet flat:** each later window beat the earlier ones, and Fragment 6 and w02 still rose at 40k, though more
  slowly. A 128-px patch holds a quarter of a 256-px one, so at 40k this run has seen as much papyrus as the 256-px run
  had by 10k.
- **False ink next to strokes:** 0.0–0.7 %.
- **Decision:** the run was resumed to 60k.

### 4.3 Final: all1-w256 to 40k, all1-p128 to 60k, the ensemble (`runs/sentinel/all1/sentinel.*` on box D)

Ink found at FPR 0.5 %, 4-pass:

| Model | Frag. 6 | 0139 region | 0814 region | 1667 w029 region | 0139 coarse | 0814 coarse | w02 fine | w02 Diamond | mean (8) | mean (6 shared) |
|---|---|---|---|---|---|---|---|---|---|---|
| **256 px: greedy average 20k + 30k + 35k (chosen)** | 0.327 | 0.241 | 0.380 | 0.182 | 0.218 | 0.330 | 0.553 | 0.430 | **0.333 ± 0.030** | **0.280** |
| 256 px: average 20k–40k | 0.327 | 0.209 | 0.360 | 0.154 | 0.213 | 0.324 | 0.565 | 0.430 | 0.323 | 0.265 |
| 256 px: average 15k–40k (planned) | 0.326 | 0.188 | 0.351 | 0.163 | 0.200 | 0.327 | 0.566 | 0.425 | 0.318 | 0.259 |
| ensemble of the two chosen models | 0.301 | 0.165 | 0.378 | 0.169 | 0.221 | 0.342 | 0.577 | 0.411 | 0.321 ± 0.030 | 0.263 |
| 128 px: greedy average 30k + 35k (40k pass) | 0.262 | 0.125 | 0.387 | 0.109 | 0.217 | 0.347 | 0.513 | 0.344 | 0.288 ± 0.028 | 0.241 |
| 128 px: average 30k–60k (planned, chosen) | 0.288 | 0.093 | 0.183 | 0.119 | 0.185 | 0.298 | 0.561 | 0.353 | 0.260 ± 0.032 | 0.194 |
| *prod1-w256 (phase 1)* | 0.327 | 0.072 | 0.395 | 0.215 | 0.054 | 0.390 | – | – | – | 0.242 |
| *prod1 (phase 1, stored)* | 0.267 | 0.132 | 0.365 | 0.118 | 0.246 | 0.334 | – | – | – | 0.244 |
| *official early average 43* | 0.130 | 0.138 | 0.390 | 0.232 | 0.141 | 0.357 | – | – | – | 0.231 |
| *r1 (95k steps)* | 0.359 † | 0.181 | 0.293 | 0.458 † | 0.232 | 0.343 | – | – | – | 0.311 |

† Not fair (§4.1).

AUC / AP of the chosen models and the ensemble:

| Model | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 coarse | 0814 coarse | w02 fine | w02 Diamond |
|---|---|---|---|---|---|---|---|---|
| 256 px chosen | 0.923 / 0.705 | 0.907 / 0.761 | 0.877 / 0.826 | 0.911 / 0.727 | 0.865 / 0.707 | 0.801 / 0.752 | 0.970 / 0.920 | 0.928 / 0.853 |
| 128 px chosen | 0.920 / 0.686 | 0.911 / 0.722 | 0.901 / 0.845 | 0.889 / 0.737 | 0.858 / 0.669 | 0.813 / 0.779 | 0.963 / 0.911 | 0.905 / 0.816 |
| ensemble | 0.931 / 0.715 | 0.916 / 0.744 | 0.898 / 0.852 | 0.914 / 0.759 | 0.872 / 0.702 | 0.816 / 0.775 | 0.971 / 0.922 | 0.924 / 0.846 |

**What the rules decided:**
- **256 px (rule 1):** the greedy average 20k + 30k + 35k. It beat the planned 15k–40k by +0.014 ± 0.007 (2.2 SE).
- **128 px (rule 1):** the planned 30k–60k average.
  - The 40k pass's greedy average (30k + 35k) is +0.028 ± 0.016 higher (1.75 SE), below the 2-SE bar.
  - That candidate was first left out of this pass by an implementation gap (earlier greedy averages were not
    carried over). The gap was fixed, and the pass re-run before the choice was used.
- **Production reading (rule 2): the 256-px model alone.** The ensemble with the chosen 128-px model is −0.012 ±
  0.012 below it, against +0.061 ± 0.016 above the 128-px model. AUC is about level (the ensemble is slightly higher on
  5 of 8 items). At the strict FPR-0.5 % end, the 256-px model alone finds more ink.
- **Phase 1 (rule 3):**
  - the 256-px refit vs prod1-w256 is **+0.037 ± 0.026** (higher; 1.4 SE);
  - the 128-px refit vs prod1 is −0.049 ± 0.056 (lower; the 30k + 35k average would be −0.003, a tie).

**What the extensions did:**
- **256 px, 25k → 40k:** the best model rose from 0.310 to 0.333, and Fragment 6 from 0.291 to 0.327.
- **128 px, 40k → 60k:** no gain on the mean.
  - Single checkpoints: 35k 0.279; 45k 0.251; 50k 0.259; 55k 0.272; 60k 0.267.
  - Fragment 6 kept rising (to 0.305 at 55k), while the shared items and w02 slipped. The 128-px window had
    plateaued by ~35k.

**False ink next to strokes:** 0.0–0.4 % for every chosen model and the ensemble. Strokes do not bleed.

**Calibration of the label-free decoy cut.**

True FDR at nominal 1 %:

| Model | Frag. 6 | 0139 region | 0814 region | 0139 coarse | 0814 coarse | w02 fine | w02 Diamond |
|---|---|---|---|---|---|---|---|
| 256 px chosen | 2.1 % | 20.7 % | 0.1 % | 6.2 % | 7.7 % | 14.3 % | 3.1 % |
| prod1-w256 (phase 1) | 2.7 % | 23.8 % | 0.0 % | 23.5 % | 0.5 % | – | – |

- On 1667 w029 the cut detects nothing at 1 %.
- The cut holds on Fragment 6, 0814 and the Diamond render, but not on the 0139 items or w02 fine. Phase 1's
  model and the official averages show the same pattern (true FDR 15–26 % on the 0139 items), so it comes from the
  decoy, not from the refit. There, the depth-reversed reading does not mimic the real false positives.
- Averaged over the items, no nominal level stays within 5 %, so rule 2's production cut is undefined.
- The cut stays label-free per sheet, but a nominal 1 % can mean ~2–20 % false discoveries depending on the scroll.

## 5. Readings (`ink9um prod readings`, `src/ink9um_train/readings.py`)

How to read with the two chosen models, on the same eight items. Rules fixed before the results.

- **Views:**
  - the 4-pass's four, already cached;
  - five more per model: in-plane ×0.6 and ×0.8 (with ×0.7 the multi-scale set of the variant study), mirror,
    transpose, and tiles 1.5× the trained window.
- **Readings:** sets of views (the mean of their pooled ranks), read by either model or by both.
  - Structured sets: each single view; every subset of the 4-pass; the multi-scale set with and without the plain
    view; four symmetries; the 4-pass plus each extra view.
  - A greedy forward selection of views.
  - All of them are scored from the cache: a fast screen first, then the full metrics for the best 12 plus the plain
    reading and the 4-pass of each model.
- **Rule:** take the best reading by the mean over the items. Every reading within 2 paired SE of it ties with it,
  and the production reading is the cheapest tied one: cost = models × views, each view one inference per depth
  direction. The best is a clear winner only if no other reading ties with it.
- **What the earlier variant study found** (official 128-px models on clean survey objects):
  - the 4-pass was the only reading that gained on every object for every model (+0.06 to +0.13 ink found);
  - single in-plane shrinks and larger tiles helped some models and not others;
  - depth changes, blur and intensity remaps hurt;
  - combiners other than the mean of ranks were within noise.

### 5.1 Results (`results/readings/all1/readings.*`)

Models: the chosen 256 px (greedy average 20k + 30k + 35k) and 128 px (average 30k–60k). Ink found at FPR 0.5 %,
mean over the eight items; true FDR of the label-free cut at nominal 1 %, averaged over the items with a detection.

| Rank | Reading | Views | Cost | Ink found | True FDR at nominal 1 % |
|---|---|---|---|---|---|
| 1 | 256 px | plain, in-plane ×0.7, 180° turn, mirror (greedy) | 4 | 0.340 ± 0.029 | 5.2 % |
| 2 | 256 px | the 4-pass + mirror | 5 | 0.338 | |
| 3 | **256 px** | **plain, in-plane ×0.7, 180° turn** | **3** | **0.336 ± 0.029** | **5.3 %** |
| 4 | 256 px | the 4-pass + tiles of 384 px | 5 | 0.335 | |
| 5 | 256 px | plain, depth ×1.25 with in-plane ×0.8, 180° turn | 3 | 0.335 | |
| 6 | 256 px | the 4-pass + transpose | 5 | 0.334 | |
| 7 | 256 px | the 4-pass (phase 1's reading) | 4 | 0.333 ± 0.030 | 7.7 % |
| 8 | both models | plain, depth ×1.25 / in-plane ×0.8, in-plane ×0.7, mirror (greedy) | 8 | 0.329 | |
| 9 | both models | the 4-pass + mirror | 10 | 0.328 | |
| 10 | 256 px | the 4-pass + in-plane ×0.8 | 5 | 0.326 | |
| 11 | both models | plain, in-plane ×0.7, 180° turn | 6 | 0.324 | |
| 12 | both models | the 4-pass | 8 | 0.321 ± 0.030 | 9.4 % |
| 13 | both models | plain | 2 | 0.300 ± 0.034 | 4.6 % |
| 14 | 256 px | plain | 1 | 0.278 ± 0.030 | 3.8 % |
| 15 | 128 px | the 4-pass | 4 | 0.260 ± 0.032 | |
| 16 | 128 px | plain | 1 | 0.251 ± 0.036 | |

The best 128-px view set in the screen (tiles of 192 px, mirror, in-plane ×0.6, transpose) reached 0.296.

**What the rule gives.**
- No clear winner: 14 readings are within 2 SE of the best.
- The cheapest tied reading is **both models, plain** (cost 2). It is 0.040 ± 0.021 below the best (1.9 SE),
  just inside the 2-SE tolerance.

**What the numbers show.**
- **Views matter; their exact set does not.**
  - The 256-px model gains +0.058 from its views: plain 0.278 → 0.336 with ×0.7 and a 180° turn.
  - The greedy selection added plain → ×0.7 (+0.037) → 180° (+0.022) → mirror (+0.004, noise) → larger tiles
    (no gain).
  - The top seven readings, all 256 px with 3–5 views, are within 0.007 of each other.
- **The 256-px model alone is best.** Once views are used, adding the 128-px model lowers the mean (both models, 4-pass:
  −0.012). It helps only plain reading (0.278 → 0.300).
- **Dropping the depth-rescale view improves the calibration.**
  - With plain, ×0.7 and 180°, the label-free cut at nominal 1 % has a true FDR of 5.3 %, against 7.7 % for the
    4-pass.
  - On the 0139 region it is 13 % against 21 %; on the 0814 coarse render 0 % against 8 %.
- **These choices were made on the sentinel itself** (eight items, ~9 cm²). The absolute numbers are optimistic, and
  the order among close readings is noise. The large effects are robust: views help, 256 px beats 128 px, and the
  ensemble does not help once views are used.

### 5.2 What to run on a sheet: every pipeline ranked (`results/readings/all1/pipelines.*`)

`ink9um prod readings --pipelines`, from the cached maps; no inference.
- **Pipelines:**
  - every candidate model of both runs (35), each read with plain; plain + ×0.7; plain + 180°; plain + ×0.7 + 180°;
    the 4-pass;
  - the ensembles of each run's best 3 models, with the same view sets;
  - the chosen models with every extra-view reading.
- **Scoring:**
  - a screen (276 pipelines, 30 s) ranks them;
  - the best 40, and the best at each cost, get the full score with a paired SE against the best.
- **Cost** = models × views: inference passes per depth direction. The label-free cut needs both directions, which
  doubles every cost alike.
- **The pick** is the quickest pipeline within one paired SE of the best: the one-standard-error rule (Hastie,
  Tibshirani & Friedman, *Elements of Statistical Learning* §7.10). This is the author's rule: when results agree within
  noise, the quicker pipeline wins.

The best pipeline at each cost:

| Cost | Pipeline | Ink found | Best − this | True FDR at nominal 1 % |
|---|---|---|---|---|
| 1 | 256 px checkpoint 35k, plain | 0.306 ± 0.029 | +0.032 ± 0.021 | 4.6 % |
| **2** | **256 px checkpoint 35k, plain + 180° turn** | **0.323 ± 0.029** | **+0.016 ± 0.017** (within 1 SE) | **4.7 %** |
| 3 | 256 px greedy average 20k + 30k + 35k, plain + ×0.7 + 180° | 0.336 ± 0.029 | +0.003 ± 0.011 | 5.3 % |
| 4 | 256 px greedy average, the 4-pass | 0.333 ± 0.030 | +0.006 ± 0.013 | 7.7 % |
| 5 | 256 px greedy average, the 4-pass + mirror | 0.338 ± 0.029 | +0.001 ± 0.013 | 7.5 % |
| 6 | **best:** 256 px average 20k–40k + 128 px checkpoint 35k, plain + ×0.7 + 180° | 0.339 ± 0.031 | 0 | 8.3 % |
| 8 | 256 px average 20k–40k + 128 px checkpoint 35k, the 4-pass | 0.330 ± 0.030 | +0.008 ± 0.005 | 8.8 % |

**Reading:**
- **Everything from cost 2 to cost 6 is within noise of the best.** The test set (eight items, ~9 cm²) cannot tell
  these pipelines apart. Its paired SEs are 0.01–0.02.
- **The rule's pick:** checkpoint 35k of the 256-px run, plain + a 180° turn, 2 passes.
- **Views and averaging interact:**
  - with 1–2 views, single late checkpoints (35k, 40k) beat the weight averages (0.322 vs ≤ 0.317 at 2 views);
  - with 3 or more views, the greedy average leads (0.336 vs 0.321 for checkpoint 35k with 3 views).
- **The ensemble of both windows** is the best point estimate (0.339), at 3× the cost of the pick. It is +0.003 above
  the best single-model pipeline with the same 3 views (the 256-px greedy average).
- **Calibration:** the cheaper pipelines have the better-calibrated label-free cut (4.6–5.3 % true FDR at nominal 1 %,
  against 7.5–8.8 % for the 4-pass and the ensembles).
- **Optimism:** the pipelines were chosen on the sentinel, so the top numbers are optimistic. Among 276 pipelines
  tried, the best is partly chosen by luck, and the gaps to it are partly noise.

## 6. Production and Hugging Face (decided 2026-10-02)

**Production: pipeline A by default, B as the alternative** (2026-10-02). Both are stored and runnable.
- **A:** the 256-px checkpoint 35k, read plain + a 180° turn (2 passes).
  - The quickest pipeline within noise of the best, at a third of the best's cost.
  - Its label-free cut is calibrated: 4.7 % true FDR at nominal 1 %.
- **B:** the 256-px greedy average 20k + 30k + 35k, read plain + ×0.7 + 180° (3 passes).
  (Not approach B of `ink_detection_iteration`, which is the 128-px model `ink9um_all1-p128/ckpt_035000.pth`.)
  - The highest single-model point estimate (0.336).
  - A weight average rather than one snapshot; +0.013 over A, within noise.
- **The cut** for both is the label-free decoy cut at nominal 1 %. It gives ~5 % true FDR on average, but 0–13 % per
  item. It is worst on the 0139 items and w02 fine, where the depth-reversed decoy does not mimic the real false
  positives.
- **Not chosen:** the ensemble of both windows (0.339, 6 passes, two models). It is within noise of A and B.

**Stored:** the chosen models are in the release's `models/`: A in `A_ink9um_all1-w256/` (its 40k complete checkpoint
and the 3-view greedy average `greedy_avg_20k-30k-35k.pth` in `checkpoints/`), B in `B_ink9um_all1-p128/`.

All small records stay in this repository: phase 1's in `../prod1_w256/records/`, phase 2's in `results/`.
