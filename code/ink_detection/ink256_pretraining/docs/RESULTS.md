# Results: the pretrained fine-tune against A

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Run:** `all1-w256-pt1` is A's network and recipe started from the masked-reconstruction pretraining `pt1` instead of
random weights, then fine-tuned 30k steps on A's exact data. It is compared with **A** (`all1-w256`, the current
production 9 µm model) on A's 8 held-out sentinel items, with A's metrics, pixels and bootstrap draws.

**Protocol:** `docs/EVALUATION_PLAN.md` (rules fixed before any score). Scored 2026-10-05 by `ink256pt evaluate` on an
RTX 4090. Raw reports: the release's `models/C_ink9um_all1-w256-pt1/reports/` (`evaluation.json`, `evaluation.md`, `fair_pairs.json`).

## 1. Verdict

**Adopted (2026-10-06): pipeline C** = pt1 average 20k–30k read 180° + vertical flip, the only approach
taken from this run. In the release: `models/C_ink9um_all1-w256-pt1/` (`C_pt1_avg_20k-30k.pth`, card, reports,
records).

**Pretraining helps, by the pre-registered rule.**
- **The rule:** pt1's pick against A's production pipeline, paired, mean over the 8 items.
  - pt1's pick: the 20k–30k weight average, read with a 180° turn + a vertical flip (2 passes): **0.363**.
  - A's production pipeline: checkpoint 35k, plain + 180° (2 passes): **0.323**.
  - Difference: **+0.040 ± 0.019 (2.1 paired SE)**, above the 1-SE bar.
- **The stricter comparisons agree in direction but are weaker** (§4). With both sides picked by the same search, the
  gain is **+0.020 ± 0.017 (1.2 SE)**. Read with A's own production reading, it is **+0.031 ± 0.018 (1.7 SE)**.
- **Summary:** pt1 finds about 0.02–0.04 more of the real ink at the same 0.5 % false-ink budget (~6–12 % relative).
  Every like-for-like comparison favours it. The sentinel is small (8 items, ~9 cm²), so only the rule's own
  comparison clears 2 SE.
- **What the score weights (§9):** the score is the mean over the items, so each item counts equally. pt1's gain comes
  from the five small ESRF items (10 % of the labelled ink). Counted in ink area over all items, the two are level:
  117.7 vs 118.6 mm² found of 255 mm², at the same 5.0 mm² of false ink. At the label-free production cut, pt1 marks
  less ink with half the false ink (114.4 mm² found, 5.6 mm² false; A: 124.6 and 11.8).

Ink found at FPR 0.5 % means: the threshold is set so 0.5 % of the true no-ink pixels are marked; the score is the share
of real ink above it.

## 2. Training curves (the trainer's online validation: Paris 4 w02 fine; a monitor only)

| Step | 5k | 10k | 15k | 20k | 25k | 30k |
|---|---|---|---|---|---|---|
| pt1 balanced accuracy | **0.827** | **0.867** | **0.877** | 0.888 | 0.886 | **0.898** |
| A balanced accuracy | 0.760 | 0.859 | 0.852 | 0.887 | 0.892 | 0.880 |
| pt1 BCE | **0.462** | **0.399** | **0.379** | **0.369** | **0.370** | **0.363** |
| A BCE | 0.497 | 0.426 | 0.406 | 0.392 | 0.380 | 0.383 |

pt1's BCE is below A's at every checkpoint. Its large early lead in balanced accuracy (+0.067 at 5k) shrinks to noise
by 20k.

## 3. Stage 1: the standalone models, plain reading

Mean over the 8 items ± SE. "vs A 35k" is paired against A's production checkpoint, run again here.

| Model | mean (8) | mean (6 shared) | vs A 35k (paired) | A at the same step |
|---|---|---|---|---|
| **pt1 average 20k–30k** | **0.328 ± 0.027** | 0.275 | +0.022 ± 0.018 | – |
| pt1 average 15k–30k | 0.318 ± 0.027 | 0.262 | +0.011 ± 0.017 | – |
| pt1 average 25k–30k | 0.315 ± 0.025 | 0.260 | +0.009 ± 0.018 | – |
| pt1 average 10k–30k | 0.303 ± 0.026 | 0.248 | −0.003 ± 0.017 | – |
| pt1 ckpt 20k | 0.302 ± 0.026 | 0.246 | −0.004 ± 0.018 | 0.270 |
| pt1 ckpt 25k | 0.300 ± 0.026 | 0.242 | −0.006 ± 0.020 | 0.268 |
| pt1 ckpt 15k | 0.276 ± 0.026 | 0.229 | −0.030 ± 0.022 | 0.287 |
| pt1 ckpt 30k | 0.271 ± 0.025 | 0.203 | −0.035 ± 0.024 | 0.267 |
| pt1 ckpt 10k | 0.260 ± 0.026 | 0.212 | −0.047 ± 0.021 | 0.253 |
| pt1 ckpt 5k | 0.233 ± 0.027 | 0.215 | −0.073 ± 0.022 | 0.177 |
| *A ckpt 35k (production)* | *0.306 ± 0.029* | *0.241* | – | |
| *A greedy 20k + 30k + 35k* | *0.278 ± 0.030* | *0.222* | – | |

- **Reproduction check passed:** A's two models re-run here scored 0.3062 and 0.2778 against the stored 0.3063 and
  0.2778. The pixels, draws and inference are A's.
- **Same step:** pt1 is ahead at 5k (+0.056), 20k (+0.032) and 25k (+0.032); level at 10k, 15k and 30k (A's
  stored numbers, unpaired).
- **Averaging matters for pt1:** single checkpoints swing at this learning rate (30k alone: 0.271; the 0139 coarse
  item drops to 0.076). Every top candidate is an average. The best, 20k–30k, is +0.026 over pt1's best checkpoint.

## 4. Stage 2: views (the top 3 pt1 averages and A's two models)

Views: plain, 180° turn, horizontal flip, vertical flip, 90° turn. Each alone and every pair: 15 readings per model.

**The best readings** (pt1's and A's from the same search):

| Reading | Views | mean (8) | mean (6) | vs A's production (paired) |
|---|---|---|---|---|
| **pt1 avg 20k–30k, 180° + vertical flip (the pick)** | 2 | **0.363 ± 0.029** | 0.314 | **+0.040 ± 0.019** |
| pt1 avg 20k–30k, vertical flip + 90° | 2 | 0.362 | 0.314 | +0.039 ± 0.019 |
| pt1 avg 15k–30k, horizontal + vertical flip | 2 | 0.362 | 0.314 | +0.039 ± 0.017 |
| pt1 avg 20k–30k, plain + 180° (A's production reading) | 2 | 0.354 | 0.303 | +0.031 ± 0.018 |
| pt1 avg 15k–30k, vertical flip (best 1-view) | 1 | 0.345 | 0.300 | +0.022 ± 0.019 |
| *A ckpt 35k, plain + 90° (A's best 2-view here)* | 2 | *0.343 ± 0.030* | *0.287* | *+0.020 ± 0.016* |
| *A ckpt 35k, plain + 180° (A's production)* | 2 | *0.323 ± 0.029* | *0.258* | – |
| *A ckpt 35k, 90° (A's best 1-view here)* | 1 | *0.318* | *0.264* | *−0.004 ± 0.020* |
| *A greedy 20k + 30k + 35k, plain + 180°* | 2 | *0.304* | *0.242* | *−0.019 ± 0.016* |

- **The pick (rule 2):** the best reading, 0.363. 16 readings, the pick included, lie within 1 paired SE of it, all
  with 2 views; no 1-view reading does. All are averages, so the rule's last criterion, the highest mean, chose the
  best itself.
- **Views help both runs about equally.** pt1: 0.328 plain → 0.363 (+0.035). A: 0.306 → 0.343 (+0.037). The best
  views differ: the vertical flip for pt1, the 90° turn for A. Both runs gain more from a symmetric pair than from
  plain + 180°.

**Fair comparisons**, paired, mean over 8 (and over the 6 items shared with phase 1):

| Comparison | pt1 | A | diff (8) | diff (6 shared) |
|---|---|---|---|---|
| **Rule: pt1's pick vs A's production pipeline** | 0.363 | 0.323 | **+0.040 ± 0.019** | +0.056 ± 0.025 |
| Both read plain + 180° (A's production reading) | 0.354 | 0.323 | +0.031 ± 0.018 | +0.045 ± 0.023 |
| Best 1-view of each (same search) | 0.345 | 0.318 | +0.027 ± 0.019 | +0.036 ± 0.025 |
| Plain vs plain | 0.328 | 0.306 | +0.022 ± 0.018 | +0.034 ± 0.023 |
| Best 2-view of each (same search; the strictest) | 0.363 | 0.343 | +0.020 ± 0.017 | +0.028 ± 0.023 |

## 5. Per item: pt1's pick against A's production pipeline

| Item | ink found pt1 | ink found A | AUC pt1 / A | AP pt1 / A | true FDR at nominal 1 %, pt1 / A |
|---|---|---|---|---|---|
| Fragment 6 | 0.320 ± 0.039 | **0.364** ± 0.032 | **0.932** / 0.915 | 0.726 / 0.729 | 4.6 % / 4.4 % |
| 0139 w016 region | 0.211 | 0.220 | 0.922 / **0.939** | 0.761 / **0.805** | 6.9 % / 8.2 % |
| 0814 46527 region | **0.368** | 0.221 | 0.887 / 0.885 | 0.837 / 0.818 | 0.4 % / 1.4 % |
| 1667 w029 region | **0.277** | 0.168 | 0.901 / 0.890 | 0.773 / 0.724 | – (no detection) |
| 0139 w016 coarse | **0.311** | 0.251 | **0.891** / 0.864 | 0.749 / 0.726 | 0.0 % / 3.2 % |
| 0814 46527 coarse | **0.399** | 0.324 | 0.788 / **0.846** | 0.753 / **0.798** | 0.2 % / 0.0 % |
| Paris 4 w02 fine | **0.615** | 0.590 | 0.979 / 0.976 | 0.943 / 0.936 | 4.9 % / 10.7 % |
| Paris 4 w02 Diamond | 0.400 ± 0.048 | **0.445** ± 0.029 | 0.921 / 0.922 | 0.844 / 0.852 | 4.3 % / 4.6 % |
| **mean** | **0.363** | 0.323 | | | **3.0 %** / 4.7 % |

- **Where pt1 gains:** the 0814 and 1667 official regions and both coarse renders (the ESRF scroll data, the prize
  scans' source), +0.06 to +0.15 each, and w02 fine (+0.025). These items are small, so their own SEs are large
  (0.06–0.13). The 0139 region is level (−0.009).
- **Where A is ahead:** Fragment 6 (−0.044, the largest held-out object) and the w02 Diamond render (−0.045). Read
  plain, the two models tie on Fragment 6 (0.325 / 0.326). The difference comes from the views each prefers.
- **Calibration:** pt1's label-free cut is better calibrated. Its true FDR at nominal 1 % is 3.0 % on average,
  against 4.7 % for A; on w02 fine it is 4.9 % against 10.7 %.
- **False ink next to strokes:** 0.0–0.3 % for both. Strokes do not bleed.

## 6. Cost

| | A | pt1 |
|---|---|---|
| Pretraining data | – | 41 volumes, 17,234 cm², ~2.6 h extraction (3090 box) |
| Pretraining | – | 21,890 steps, 4.4 h on an RTX 3090 (~3.0 h on a 4090) |
| Fine-tuning | 40k steps, ~4.3 h (4090) | 30k steps: 5k on the 3090 (~1 h), 25k on a 4090 (~2.8 h + 8 min start-up) |
| Reading a sheet | 2 passes (production) | 2 passes (the pick) |
| Model | one checkpoint | one weight average of 3 checkpoints (same size) |

The evaluation took ~82 min on the 4090: stage 1 37 min, stage 2 45 min. The plan estimated 25–30 min. Each view
costs ~5 s per item part on the GPU, which A's records did not show.

## 7. Caveats

- **Small test set:** 8 items, ~9 cm². Only the rule's comparison clears 2 SE; the strictest is 1.2 SE.
- **Selection optimism:** both picks are chosen on the sentinel. pt1's comes from 45 readings. A's production pick
  came from A's own 276-pipeline search, but in this search A's best (0.343) beats its production reading. The
  strictest row of §4 matches the searches.
- **Not compared here:** A's pipeline B (greedy average, plain + ×0.7 + 180°: 0.336) and A's best recorded pipeline
  (0.339, 6 passes, two models). They need the ×0.7 scale view, which this light protocol leaves out. Their point
  estimates are below pt1's pick (0.363), but unpaired.
- **Unequal budgets:** pt1 stopped at 30k, while A's production checkpoint is 35k. pt1 also spent the pretraining
  (§6).
- **Two boxes:** pt1's steps 0–5k ran on a 3090, 5k–30k on a 4090, an exact resume.

## 8. Where everything is

- **Pretrained model (pt1):** the release's `models/pretrained/C_pt1_masked_reconstruction/` (export, the weights at
  5k–21,890, the last complete state).
- **Fine-tune checkpoints 5k–30k** and the 30k complete state: the release's `models/C_ink9um_all1-w256-pt1/checkpoints/`.
- **The pick's model** (the 20k–30k weight average): `models/C_ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth`, rebuilt
  with `select_model.soup` from checkpoints 20k, 25k and 30k.
- **Reports:** the release's `models/C_ink9um_all1-w256-pt1/reports/`; records of the pretraining run: the release's `models/pretrained/C_pt1_masked_reconstruction/records/`.

## 9. All pipelines ranked, in ink area (`detail_counts.json` of the release's `models/C_ink9um_all1-w256-pt1/reports/`)

**The test set in area:** 255.2 mm² of labelled ink and 1,007.7 mm² of labelled no-ink papyrus. Three large items hold
90 % of the ink: Fragment 6 44.7 mm², w02 fine 100.1, w02 Diamond 83.7. The five ESRF items hold 26.7 mm² together
(0139 region 3.8, 0814 region 5.5, 1667 w029 8.1, 0139 coarse 3.8, 0814 coarse 5.5).

**At FPR 0.5 %** every pipeline marks the same 5.0 mm² of no-ink papyrus as ink (0.5 % of it, the false-ink budget).
They differ only in how much real ink lies above that threshold.

**Ranked by the deciding score** (358 pipelines: this evaluation's 87 and A's study's 276, duplicates once):

| Rank | Pipeline | Passes | Ink found, item mean | Ink found / missed (mm²) | At the label-free cut: found / false (mm²), precision | AUC / AP (item means) |
|---|---|---|---|---|---|---|
| 1 | pt1 avg 20k–30k, 180° + vertical flip | 2 | 0.363 | 117.7 / 137.5 | 114.4 / 5.6, 95.4 % | 0.903 / 0.798 |
| 2 | pt1 avg 20k–30k, vertical flip + 90° | 2 | 0.362 | 117.9 / 137.3 | 111.2 / 5.8, 95.0 % | 0.899 / 0.794 |
| 3 | pt1 avg 15k–30k, horizontal + vertical flip | 2 | 0.362 | 117.8 / 137.4 | 108.2 / 4.5, 96.0 % | 0.901 / 0.797 |
| 4 | pt1 avg 15k–30k, vertical flip + 90° | 2 | 0.361 | 116.9 / 138.3 | 106.0 / 4.7, 95.8 % | 0.897 / 0.792 |
| 5 | pt1 avg 25k–30k, 180° + vertical flip | 2 | 0.358 | 118.1 / 137.2 | 123.5 / 8.0, 93.9 % | 0.901 / 0.795 |
| 29 | A ckpt 35k, plain + 90° (A's best anywhere) | 2 | 0.343 | 117.5 / 137.7 | 126.6 / 13.4, 90.4 % | 0.905 / 0.796 |
| 35 | A 256-px avg 20k–40k + 128-px ckpt 35k, plain + ×0.7 + 180° (A's study best) | 6 | 0.339 | 113.4 / 141.8 | true FDR 8.3 % | – |
| 38 | A greedy 20k + 30k + 35k, plain + ×0.7 + 180° (A's pipeline B) | 3 | 0.336 | 114.4 / 140.8 | true FDR 5.3 % | – |
| 70 | A ckpt 35k, plain + 180° (A's production pipeline) | 2 | 0.323 | 118.6 / 136.6 | 124.6 / 11.8, 91.4 % | 0.905 / 0.798 |

- **By the deciding score,** the top 28 pipelines are all pt1's. A's best is rank 29; its production pipeline is
  rank 70.
- **By ink area found** (123 pipelines with per-item numbers), the top 10 lie within 118.0–119.6 mm², pt1's and A's
  mixed. A's production pipeline is 5th (118.6), pt1's pick 15th (117.7). The difference, ~1 mm² of 255, is noise.
- **Threshold-free (AUC, AP):** level (0.903 / 0.798 against 0.905 / 0.798).
- **At the label-free cut,** the threshold used on unlabelled prize sheets, pt1 is more conservative and cleaner:
  ~10 mm² less ink marked, half the false ink, precision 95 % against 91 %.
- **In short:** pretraining improves the small ESRF items, the prize scans' own source, and the calibration of the
  label-free cut. On the large items, Fragment 6 and the Diamond render, A is as good or better. Over all labelled ink
  the two find the same amount.

**Single pt1 checkpoints with views** (asked for after the evaluation; ranks among the 371 pipelines scored by then;
`results/evaluation/ck30_detail.json`, `ck25_detail.json`, `ck30f_detail.json`):

| Rank | Pipeline | Score | Found / missed (mm²) | Label-free cut: found / false (mm²), precision | AUC / AP |
|---|---|---|---|---|---|
| 18 | pt1 ckpt 30k, plain + 180° | 0.349 | 115.8 / 139.4 | 119.6 / 7.8, 93.9 % | 0.898 / 0.787 |
| 26 | pt1 ckpt 25k, plain + 90° | 0.344 | 113.9 / 141.3 | 103.4 / 4.3, 96.0 % | 0.891 / 0.782 |
| 30 | pt1 ckpt 25k, plain + 180° | 0.343 | 114.7 / 140.5 | 100.6 / 3.1, 97.1 % | 0.896 / 0.788 |
| 39 | pt1 ckpt 30k, 180° + vertical flip (the averages' best reading) | 0.339 | 115.7 / 139.5 | 124.1 / 9.9, 92.6 % | 0.889 / 0.776 |
| 110 | pt1 ckpt 30k, plain + 90° | 0.314 | 113.1 / 142.1 | 113.9 / 8.3, 93.2 % | 0.894 / 0.780 |
| 159 | pt1 ckpt 25k, plain | 0.300 | 107.9 / 147.3 | 62.1 / 1.2, 98.0 % | 0.893 / 0.780 |
| 219 | pt1 ckpt 30k, plain | 0.271 | 108.2 / 147.0 | 105.7 / 5.2, 95.3 % | 0.898 / 0.774 |

Paired, the same reading on both, against A's production checkpoint (35k):
- pt1 30k vs A 35k, plain + 180°: +0.026 ± 0.020;
- pt1 30k vs A 35k, plain + 90°: −0.029 ± 0.024;
- each with its better view (pt1 30k + 180° against A 35k + 90°): +0.007 ± 0.022, a tie;
- pt1's best average against pt1 30k + 180°: +0.013 ± 0.014;
- pt1 30k, 180° + vertical flip: −0.011 ± 0.008 against its own plain + 180°, +0.016 ± 0.019 against A's production,
  −0.004 ± 0.020 against A's best; the 20k–30k average with that reading is +0.024 ± 0.012 above it. The best view
  differs per model: plain + 180° for pt1 30k, either second view for 25k, 90° for A, 180° + vertical flip for the
  averages.

With a second view, a single pt1 checkpoint is level with A's best single-checkpoint reading. Read plainly, single
pt1 checkpoints are weak because one or two small items collapse (30k: 0139 coarse 0.076); the second view repairs
them, as averaging does. The averages add ~0.01–0.02 on top.

## 10. Automatic labels: pipeline C in the label study (2026-10-06)

The automatic labels of `ink_detection_iteration` come from A's probabilities with fixed thresholds: ink smoothed ≥
0.75, no ink ≤ 0.28 within ± 0.27 mm. The label study (`ink_detection_iteration/results/label_study/report.md`,
section "Production pipeline C") ranks approaches for those labels on held-out scrolls. A threshold is chosen on the
other scrolls; the score is the net benefit at 98 % (ink) or 99.6 % (no ink) purity. C was scored there exactly like
its 73 approaches. Checks: the same 8 items; A re-run on the 4090 reproduces the stored results at the primary levels.

| | Ink, 98 % (77 approaches) | No ink, 99.6 % (77 approaches) |
|---|---|---|
| Best approach | A + 128-px model, plain + ×0.7 + 180°: 11.8 % found, 0.44 % wrong | 128-px model, plain: 14.8 % found, 0.34 % wrong |
| A (production's pipeline), recalibrated | rank 49 | rank 31 |
| **C, recalibrated** | **rank 68**: 8.9 % found, 4.2 % wrong | **rank 72**: fails on PHerc0814 (7.4 % wrong) |
| A as it runs (production) | 22.2 % found, 3.44 % wrong (worst item 7.95 %) | 13.6 % found, 0.31 % wrong (worst 0.35 %), held on every item |
| **C as it would run** (production's thresholds) | 29.4 % found, **6.08 % wrong** (worst 12.16 %) | **18.2 % found, 0.06 % wrong**, but 1.35 % on the PHerc0814 render |

- **At A's thresholds C is not a substitute:**
  - ink at 0.75: dirtier, 17 % of the wrong pixels far from any stroke, 4 blobs without ink;
  - no ink at 0.28: fails inside strokes on PHerc0814.
- **Why the sentinel favours C and the labels do not:**
  - The sentinel sets a threshold per item: it scores the ranking of pixels within each item.
  - The labels use one absolute probability threshold for every scroll.
  - C ranks within an item better, but its probability scale is higher and varies more between scrolls.
- **C's own thresholds** (`ink_detection_iteration/results/label_study/c_ink_practical.py`, `c_thresholds.py`):
  - **Green and orange:** the loosest at which C's real errors (wrong ink marks more than 0.1 mm from any stroke;
    fringe allowed) are no larger a share of its marks than A's at 0.75 and 0.6.
  - **Red:** the loosest at which C's no-ink marks are at least as pure as A's on every item.

| | Green (ink) | Orange (shown) | Red (no ink) |
|---|---|---|---|
| Rule and threshold | smoothed ≥ **0.765** | smoothed ≥ **0.665** | max ± 0.27 mm ≤ **0.27** |
| Six ESRF items: found / wrong (real errors) | 11.53 / 0.46 mm² (0.76 %); A: 11.45 / 0.41 mm² (0.80 %) | 44.0 % of the ink, 6.3 % real errors; A at 0.6: 46.3 %, 6.5 % | 54.5 / 0.001 mm²; A: 83.3 / 0.26 mm² |
| Paris 4 w02 | 51.6 / 0.33 mm² (0.24 %); A: 58.4 / 0.44 mm² (0.29 %) | 56.9 %, 2.1 %; A: 62.4 %, 2.8 % | 110.6 / 0.008 mm²; A: 147.5 / 0.19 mm² |
| Held out (each scroll left out) | 0.765 in 4 of 5 folds; as clean as A on the held-out scroll except Fragment 6 (1.5 vs 0.05 %) | 0.64–0.685 | 0.27, set by PHerc0814 (as A's 0.28) |

- **Summary:** C's ink labels match A's on the ESRF items; its no-ink labels are almost free of error at 65–75 % of
  A's coverage.
- **Status:** A's labels stay as they are. Since 2026-10-08 C is approach C of `ink_detection_iteration`'s
  iteration-0 grid (frozen), shown with these thresholds. They are pointers for a tool reviewed with the drawn labels, not guarantees.
- **Where:** `ink9um_train/README.md` ("Automatic labels, per pipeline").
