# C: A's network pretrained without labels on 41 scan volumes, then trained like A

**What it is.** A's network and recipe started from a masked-reconstruction pretraining (`pt1`) instead of random
weights: 60 % of the 16-px columns of a crop hidden and reconstructed, on flattened sheets fitted to the official m7
surface predictions of 41 official scan volumes (27 survey scans at level 0, 14 fine scans at level 2; 17,234 cm²,
63,389 patches), the held-out items' surfaces excluded with a 2 mm margin. Then A's data, quotas, schedule and
augmentation for 30,000 steps, from the pretrained export with a fresh ink head.

| | |
|---|---|
| File | `C_pt1_avg_20k-30k.pth` (191.6 MB): uniform weight average of checkpoints 20k, 25k, 30k of run `all1-w256-pt1` |
| Pretraining | 21,890 steps (warm-up, constant rate, a 4,000-step linear cool-down from step 17,890), seed 0: [`../pretrained/C_pt1_masked_reconstruction/`](../pretrained/C_pt1_masked_reconstruction/README.md) |
| Chosen by | the rule fixed before scoring: the pick (among 45 readings) against A's production pipeline, paired: **+0.040 ± 0.019** (2.1 SE) |
| Reading | 180° turn + vertical flip |
| Label rules | green ≥ 0.765, orange ≥ 0.665: the loosest at which C's real errors (beyond 0.1 mm of a stroke) are no larger a share than A's at 0.75 / 0.6, on the six ESRF items and on Paris 4; red ≤ 0.27: the loosest at least as pure as A on every item |

## Held-out results

| | |
|---|---|
| Ink found at FPR 0.5 % | **0.362 ± 0.031** (AUC 0.903, AP 0.799) |
| The six ESRF items | 0.314 |
| Green at 0.765 | 28.1 % found; 1.21 % wrong, 0.41 % beyond 0.1 mm |
| Red at 0.27 | 16.1 % found; 0.02 % wrong (the purest red of the single models) |
| Label-free decoy cut, true FDR at nominal 1 % | 3.0 % (the best calibrated) |
| Through 20 test-time views (mean) | 0.348 ± 0.029 |

Pretraining's gain sits on the small ESRF items, the prize scans' source; counted in ink area C and A are level
(117.7 vs 118.6 mm² of 255 mm² found at the same false-ink budget).

**Online validation** (Paris 4 w02; balanced accuracy / BCE): 5k 0.827 / 0.462, 10k 0.867 / 0.399, 15k 0.877 / 0.379,
20k 0.888 / 0.369, 25k 0.886 / 0.370, 30k 0.898 / 0.363; below A's BCE at every checkpoint.

**C's pretraining saw PHerc0211's CT.** PHerc0211 (20250821151803) is one of the 41 pretraining volumes, without any
label; part of the validation sheet's papyrus may lie in its crops. A, B, D and D1 never saw it.

Records: `records/finetune/` (the supervised run), `records/heldout_scores.json`, `reports/` (`evaluation.*`: every
candidate and reading against A; `fair_pairs.json`, `detail_counts.json`); the pretraining's records in
`../pretrained/C_pt1_masked_reconstruction/records/`. `checkpoints/`: 5k–30k (weights only), 30k complete (to resume),
and a 33k cool-down (the 30k state resumed with its learning rate cooled to 0; never scored). Licence: CC BY-NC 4.0 (`LICENSE`).
