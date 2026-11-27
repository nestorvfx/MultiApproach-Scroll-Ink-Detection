# D: ResNet3D-50 + 2-D U-Net (the official PHerc. 1667 ink models' architecture), trained like A

**What it is.** The network of the official PHerc. 1667 ink models (`scrollprize/PHerc.1667-iteration-*`, MIT): a
ResNet3D-50 encoder, each stage max-pooled over depth, and a 2-D U-Net decoder, its encoder started from Kinetics video
weights (`r3d50_KM_200ep.pth`, [`../pretrained/r3d50_KM_200ep/`](../pretrained/r3d50_KM_200ep/README.md)), a fresh
decoder. Trained at the native ~9.6 µm with A's 256-px window on exactly A's data, quotas, augmentation, loss and
schedule; only the network and its optimiser differ. (The official PHerc. 1667 model itself, reading a 9.362 µm scan
resampled to its 2.4 µm, found nothing.)

| | |
|---|---|
| File | `D_greedy_5k-20k-25k.pth` (333.6 MB): uniform weight average of checkpoints 5k, 20k, 25k of run `all1-r3d50` |
| Training | 40,000 steps of A's 104,167-step cosine, batch 64 in one pass with activation checkpointing per residual block, AdamW 3e-4 (weight decay 0.01), fp16, `--compile`; 1.54 steps/s on an RTX 5090 |
| Chosen by | the greedy weight average (Wortsman et al.) over the best five checkpoints: 0.356 with the 4-pass, +0.035 ± 0.013 over the planned averages (which tie A's); then the cheapest view set within one paired SE |
| Reading | plain + depth ×1.25 with in-plane ×0.8 + 180° turn |
| Label rules | green ≥ 0.75, orange ≥ 0.615, red ≤ 0.26 (C's rule against A on the same pixels; leaving a scroll out moves them by ≤ 0.035) |

## Held-out results

| | |
|---|---|
| Ink found at FPR 0.5 % | **0.380 ± 0.033**, the best single reading (AUC 0.895, AP 0.781); held out by scroll 0.379 |
| Against A / C, paired | +0.058 ± 0.024 / +0.018 ± 0.021 |
| The six ESRF items | 0.317 |
| Green at 0.75 | 32.5 % found; 1.26 % wrong, 0.32 % beyond 0.1 mm |
| Red at 0.26 | 3.0 % found, 0.00 % wrong: D's red finds little; use the median of A–D for red |
| Label-free decoy cut, true FDR at nominal 1 % | 9.1 % (the least reliable) |
| Through 20 test-time views (mean) | 0.355 ± 0.035 (its 3-view reading is better) |

It finds the most ink at the strict end on five of the eight items; A and C lead on Fragment 6.

**Online validation** (Paris 4 w02; balanced accuracy / BCE): 5k 0.863 / 0.352, 10k 0.889 / 0.361, 15k 0.912 / 0.350,
20k 0.898 / 0.357, 25k 0.912 / 0.350, 30k 0.913 / 0.356, 35k 0.900 / 0.343, 40k 0.910 / 0.344.

Records: `records/`, `reports/` (`sentinel.*`: every checkpoint; `approach_d.*`: averages, views, thresholds;
`labels_metrics_basis.json`). `checkpoints/`: every 5k checkpoint 5k–40k (weights only), 40k complete (to resume),
and a 43k cool-down (the 40k state resumed with its learning rate cooled to 0; not selected). Licence: CC BY-NC 4.0; the network's code MIT (`LICENSE`).
