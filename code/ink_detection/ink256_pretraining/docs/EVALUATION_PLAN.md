# Evaluation plan: the pretrained fine-tune against A (planned, not scheduled)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Status:** run 2026-10-05 at the author's word, after fine-tuning reached 30k (`ink256pt evaluate`); results in
`docs/RESULTS.md`. The rules below were fixed before any sentinel score of the run existed. The time estimate in §6
was low: it took ~82 min (each view ~5 s per item part on the GPU).

**The question.** Does masked-reconstruction pretraining make A's network better at finding ink on held-out papyrus,
not only faster to train? It is scored on A's held-out items with A's metrics, so A's numbers compare directly.

**The design (2026-10-05):** a light evaluation. First the best standalone model, read plainly; then the
simplest test-time variations (flips, rotations, at most 2 views) on the top 3. Not A's full protocol (the 4-pass on
every candidate, scale and tile views, a greedy view search, a 276-pipeline ranking: ~2–2.5 h); this takes ~25–30 min.

## 1. What is compared

| | A (current production, the reference) | pt1 (this work) |
|---|---|---|
| Run | `all1-w256`: random init, 40k steps | `all1-w256-pt1`: init from the pretrained export (`pt1`, 21,890 MAE steps on 41 volumes), 30k steps |
| Data, recipe, schedule, augmentation, quotas, seed | all1 layout, A's recipe | identical (built by `ink256pt finetune-data`, checked item by item against A's splits) |
| Production pipeline | ckpt 35k, plain + 180° (2 passes): **0.323** | chosen by the rules below |

**A's scores at the readings used here** (ink found at FPR 0.5 %, mean over the 8 items; A's pipeline screen,
`ink9um_train/experiments/all1_refit/results/readings/all1/pipelines.json`):

| A | 5k | 10k | 15k | 20k | 25k | 30k | 35k | 40k | greedy 20k + 30k + 35k |
|---|---|---|---|---|---|---|---|---|---|
| plain | 0.177 | 0.253 | 0.287 | 0.270 | 0.268 | 0.267 | 0.306 | 0.284 | 0.278 |
| plain + 180° | 0.206 | 0.260 | 0.297 | 0.285 | 0.315 | 0.304 | 0.323 | 0.322 | 0.304 |

| A, averages | 10k–25k | 15k–25k | 15k–40k | 20k–40k | 25k–40k |
|---|---|---|---|---|---|
| plain | 0.252 | 0.276 | 0.275 | 0.270 | 0.275 |
| plain + 180° | 0.287 | 0.297 | 0.301 | 0.315 | 0.317 |

A's best pipeline with more views was 0.336–0.339 (3–6 passes); its full per-item results with the 4-pass are in
`results/sentinel/all1/sentinel.json` there.

## 2. Items and metrics (A's, unchanged)

- **Items:** the 8 sentinel items (Fragment 6; the official regions 0139 w016, 0814 46527, 1667 w029; the coarse
  0139 w016 and 0814 46527; Paris 4 w02 fine and Diamond), the same pixels and the same fixed 1 mm block-bootstrap
  draws (`sentinel.items()`).
- **Deciding metric:** ink found at FPR 0.5 %, the mean over the 8 items with its paired SE.
- **Also reported, per item:** AUC, AP, the true FDR of the label-free decoy cut at nominal 1 % (each view is run in
  both depth directions for it), false ink next to strokes; the mean over the 6 items shared with phase 1 (it leaves
  out Paris 4 w02, whose own scroll is the largest training group); Fragment 6 alone.
- **The trainer's online validation** (Paris 4 w02 fine, balanced accuracy / BCE every 5k) is a monitor, reported
  beside A's, never used for a choice.

## 3. The two stages

**Stage 1: the standalone models (plain reading).**
- pt1 candidates: checkpoints 5k–30k and the uniform weight averages 10k–30k, 15k–30k, 20k–30k, 25k–30k.
- A's production checkpoint (35k) and greedy average, from the model store
  (read only), are run again on the same pixels. Their plain means
  must reproduce A's stored 0.306 and 0.278 (to the third decimal): the same items, draws and inference. Every
  comparison with them is then a paired difference.
- Same-step comparison with A's other checkpoints uses A's stored means (above): the same pixels and draws, but
  unpaired (A's per-draw values were not kept).

**Stage 2: views on the top 3 standalone models.**
- Views: plain, 180° turn, horizontal flip, vertical flip, 90° turn. Each is run once per model; its prediction is
  turned back before scoring.
- Readings: each view alone, and every pair of views (the mean of their pooled ranks, A's combiner): 5 singles and
  10 pairs per model, 45 readings in all, scored from the cached predictions.
- A's production checkpoint (35k) and greedy average get the same views, so every reading has a paired A counterpart
  at the same cost.

## 4. Rules (fixed before any score)

1. **Top 3:** the three pt1 candidates with the highest plain mean over the 8 items go on to stage 2.
2. **pt1's pick:** the best reading of stage 2 by the mean over the 8 items; the pick is the cheapest reading within
   1 paired SE of it (1 view before 2; among equals, a single checkpoint before an average). The one-standard-error
   rule, as A's production was picked.
3. **Verdict on pretraining:** pt1's pick against A's production pipeline (ckpt 35k, plain + 180°), paired, at the
   same cost:
   - higher by more than 1 paired SE: **pretraining helps**;
   - within 1 SE: **a tie**; A stays (it needs no pretraining step);
   - lower by more than 1 SE: **pretraining hurts**.
   Reported beside it: the best plain reading against A's best plain reading (35k, 0.306); the 6-shared-item mean;
   Fragment 6.
4. **Production:** pt1 replaces A's pipeline only if the verdict is "helps". Uploading or replacing anything on
   a model store is the author's decision.

## 5. Caveats recorded with the results

- **Small test set:** 8 items, ~9 cm²; the SE of a mean is ~0.03 and paired SEs ~0.01–0.02. Differences below that
  are noise.
- **Selection optimism:** both runs' picks are chosen on the same sentinel, so their top numbers are equally
  optimistic. A searched more readings (276 pipelines) than this plan (45), which favours A's best numbers slightly.
- **Unequal budgets:** pt1 fine-tunes 30k steps; A's production checkpoint is 35k. pt1 also spent the pretraining:

  | | A | pt1 |
  |---|---|---|
  | Pretraining data | – | 41 volumes, 17,234 cm², ~2.6 h extraction (3090 box, 6 volumes at a time) |
  | Pretraining | – | 21,890 steps, 4.4 h on an RTX 3090 (~3.0 h on a 4090) |
  | Fine-tuning | 40k steps, ~4.3 h (4090, 2.6 steps/s) | 30k steps: 5k on the 3090 (~1 h), 25k on a 4090 (~2.8 h) |

- **Two boxes:** pt1's steps 0–5k ran on the 3090, 5k–30k on a 4090 (exact resume: model, optimizer, schedule, step;
  the batch sampler skipped the 5,000 batches already seen).
- **The 5k online validation ran on the second box,** right at the resume: the first box's run was killed by its
  45 GB RAM limit during that validation, after the 5k checkpoint was written.

## 6. How it runs (when scheduled)

- **Code (ink9um_train, small):** the sentinel's candidate list takes run `all1-w256-pt1` with the windows above and
  A's two HF models as fixed candidates; a stage-2 view list (plain, rot180, flipx, flipy, rot90) and the
  single / pair readings, reusing the readings module's inference cache and scoring.
- **Order:** download A's two models → stage 1 (with the reproduction check) → stage 2 → the report.
- **Time (one RTX 4090, ~43 s per view per model for both depth directions, from A's readings run):**

  | Step | Time |
  |---|---|
  | Items loaded, averages built | ~3–5 min |
  | Stage 1: ~10 pt1 candidates + A's 2 models, plain | ~9 min |
  | Stage 2: 3 pt1 models × 4 views | ~9 min |
  | Stage 2: A's 2 models × 4 views | ~6 min |
  | Scoring (bootstrap means, paired SEs) | ~1–2 min |
  | **Total** | **~25–30 min** |

- **Disk:** small; cached predictions and averages of ~0.2 GB each.

## 7. What gets documented

`docs/RESULTS.md` in this folder, with the raw reports in `results/`:
- the online validation curve against A's;
- stage 1: every pt1 candidate, plain, per item, beside A at the same step; the reproduction check of A's models;
- stage 2: the 45 readings of the top 3 and A's two models with the same views, the best at 1 and 2 views, the pick;
- the verdict, with AUC / AP, the decoy-cut calibration and false ink next to strokes for pt1's pick and A's
  production pipeline;
- the compute table (§5) and figures (CT layer, labels, A's and pt1's predictions at the item's FPR-0.5 % threshold).
