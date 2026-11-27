# B: the official 9 µm recipe, 128-px window, retrained on all1

**What it is.** A's sibling: the same recipe, data and schedule with the recipe's own 128-px window (34.5 M parameters).
It reads 1.23 mm squares, about half a letter, so a letter it shows is never the invention of one window. A second
opinion beside A, C, D and D1, not a better detector.

| | |
|---|---|
| File | `ckpt_035000.pth` (138.4 MB): checkpoint 35,000 of run `all1-p128` |
| Input | 17 × 128 × 128 voxels |
| Training | as A ([`../A_ink9um_all1-w256/MODEL_CARD.md`](../A_ink9um_all1-w256/MODEL_CARD.md)), 60,000 steps of the 104,167-step cosine (resumed at 40k) |
| Chosen by | the run's best single checkpoint (0.279 ± 0.029 with the 4-pass reading; the planned 30k–60k average 0.260; the run plateaued by ~35k) |
| Reading | plain + 180° turn (A's views) |
| Label rules | green ≥ 0.743, orange ≥ 0.6, red ≤ 0.307: the loosest measured thresholds whose pooled wrong share stays at A's |

## Held-out results

| | |
|---|---|
| Ink found at FPR 0.5 % | **0.284 ± 0.030** (AUC 0.892, AP 0.775) |
| The six ESRF items | 0.235 |
| Green at 0.743 | 17.0 % found; 0.61 % wrong, 0.27 % beyond 0.1 mm |
| Red at 0.307 | 16.2 % found; 0.16 % wrong |
| Through 20 test-time views (mean) | 0.294 ± 0.030 |

**Online validation** (Paris 4 w02; balanced accuracy / BCE): 5k 0.594 / 0.616, 10k 0.732 / 0.547, 15k 0.719 / 0.519,
20k 0.802 / 0.471, 25k 0.835 / 0.456, 30k 0.816 / 0.470, 35k 0.862 / 0.425, 40k 0.848 / 0.421, 45k 0.854 / 0.410,
50k 0.859 / 0.414, 55k 0.858 / 0.412, 60k 0.864 / 0.401.

Records: `records/` (as A; B has no sampling record), `reports/` (`sentinel.md`, `pipelines.md`). No other checkpoint of
the run was kept. Licence: CC BY-NC 4.0 (`LICENSE`).
