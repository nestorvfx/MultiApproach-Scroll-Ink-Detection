# A: the official 9 µm recipe, 256-px window, retrained on all1

**What it is.** The ScrollPrize/villa ink recipe `aligned21_hybrid_3d2d` (the recipe of `scrollprize/ink_9um`; villa
commit 542c6dea): a 3-D stem over 17 layers feeding a 2-D U-Net (`vesuvius_unet_3d_stem_2d`), here at a 256-px window
(47.9 M parameters), trained from random weights on every usable labelled object (all1,
[`../../training/README.md`](../../training/README.md)). The reference the other approaches are measured against, and the
approach the iterative pipeline fine-tunes by default.

| | |
|---|---|
| File | `A_ckpt_035000.pth` (191.7 MB, sha256 in `SHA256SUMS`): checkpoint 35,000 of run `all1-w256` |
| Input | 17 × 256 × 256 voxels (± 75 µm around the mesh; 2.46 mm at 9.6 µm, 2.40 mm at PHerc0211's 9.362 µm) |
| Training | 40,000 steps of a 104,167-step cosine (1,000 warm-up), batch 64, SGD 0.01 (momentum 0.99, Nesterov), weight decay 3e-5, BCE (label smoothing 0.5) + Dice, fp16, seed 42; the official augmentation plus a free in-plane rotation and a 0.85–1.0 scale, without inversion and cutout (on the GPU); resumed at 25k |
| Chosen by | the one-standard-error rule over 276 model × view pipelines: the cheapest within one paired SE of the best (0.339, a 6-pass ensemble) |
| Reading | plain + 180° turn, forward (the probability); the same depth-reversed (the decoy) |
| Label rules | green: probability smoothed 0.05 mm ≥ 0.75; orange ≥ 0.6; red: maximum within ± 0.27 mm ≤ 0.28 |

## Held-out results (8 public labelled items none of the models trained on)

| | |
|---|---|
| Ink found at FPR 0.5 % | **0.323 ± 0.030** (AUC 0.906, AP 0.801) |
| The six ESRF items | 0.257 |
| Green at 0.75 | 30.7 % of the labelled ink found; 1.44 % of the marks wrong, 0.52 % farther than 0.1 mm from a stroke |
| Red at 0.28 | 23.2 % of the labelled no ink found; 0.25 % wrong |
| Label-free decoy cut, true FDR at nominal 1 % | 4.7 % |
| Through 20 test-time views (mean) | 0.349 ± 0.029 (+0.026 ± 0.011 over its reading) |

Per item, per group and how the rules were set: [`../../SUPPLEMENTARY.md`](../../SUPPLEMENTARY.md) §2–§5.

**Online validation** (Paris 4 w02 fine, held out; balanced accuracy / BCE): 5k 0.760 / 0.497, 10k 0.859 / 0.426,
15k 0.852 / 0.406, 20k 0.887 / 0.392, 25k 0.892 / 0.380, 30k 0.880 / 0.383, 35k 0.897 / 0.372, 40k 0.886 / 0.371
(`records/validation_metrics.jsonl`).

## Records

`records/`: `train_config.json` (as run, the last segment), `train_config_0-25k.json` and `ink9um_run_0-25k.json` (the
first segment), `ink9um_run.json` (data, splits, quotas, augmentation), `data_check.json` (the split check),
`sampling_observed.json` (the windows actually drawn), `validation_metrics.jsonl`, `heldout_scores.json`. `reports/`:
`sentinel.*` (every checkpoint and average on the held-out items), `readings.*` (extra views), `pipelines.*` (the 276
pipelines ranked). `checkpoints/`: checkpoint 40k (weights only, and complete to resume the run) and the weight average of checkpoints
20k + 30k + 35k (`greedy_avg_20k-30k-35k.pth`; read plain + ×0.7 + 180°: 0.336, `reports/pipelines.md`).

Licence: weights and records CC BY-NC 4.0 (`LICENSE`).
