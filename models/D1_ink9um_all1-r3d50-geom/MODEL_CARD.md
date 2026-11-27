# D1: D trained with geometric, contact and ink augmentation

**What it is.** D's network, data, loss and Kinetics start, trained with ink9um_train's geometric, contact and ink
augmentation (`INK9UM_GEOM_AUG=default`, `code/ink_detection/ink9um_train/src/ink9um_train/geom_aug.py`). It targets
what the training corpus lacks and the prize scrolls have: the next winding pressed against the written face (contact),
other voxel sizes, writing sizes and sheet thicknesses, the distortions of a flattened mesh, oblique sampling, softer
scans (an over-retrieved phase reconstruction, depth blur) and ink of either contrast sign. Every augmentation keeps the
labels true, runs on the GPU on the raw batch before the curated graph, leaves 20 % of windows clean and allows at most
two strong draws per window ([`../../training/README.md`](../../training/README.md) §5).

| | |
|---|---|
| File | `d1_avg_20k-25k.pth` (333.6 MB, sha256 in `SHA256SUMS`): uniform weight average of checkpoints 20k and 25k of run `all1-r3d50-geom` |
| Training | a 60,000-step cosine (1,000 warm-up), batch 64, AdamW 3e-4 (weight decay 0.01), fp16, `--compile`, one NVIDIA B200, 3.3–3.7 steps/s with the augmentation one batch ahead on a side stream; stopped by the compute budget after checkpoint 25k (2.33 h) |
| Chosen by | `d1_eval` (rules fixed before scoring): the checkpoints and averages read with D's views (the 20k–25k average best, 0.350); then 36 views and a reading search. The search's own pick (2 views, 0.380) fell to 0.300 when repeated with each scroll held out, so the reading is the fixed **mean of 20 views**, the best fixed reading on every held-out scroll |
| Reading | the mean of the 20 test-time views (forward): the 8 symmetries of the square; in-plane ×0.8 / 0.9 / 1.15 / 1.3; depth ×1.25 with in-plane ×0.8; depth ×0.85 / ×1.15; the 17-layer window moved −2 / −1 / +1 / +2 layers; blur 0.8 px |
| Label rules | green ≥ 0.785, orange ≥ 0.625, red ≤ 0.245 (C's rule against A's recorded production purity; leaving a scroll out: green 0.725–0.815, red 0.24–0.245) |

## Held-out results

| | |
|---|---|
| Ink found at FPR 0.5 % | **0.361 ± 0.030**, AUC **0.914**, AP **0.810** (the best AUC / AP of the single models) |
| Held out by scroll | 0.361, above D's reading of the same model (0.350) on every scroll |
| The six ESRF items | 0.287 |
| Green at 0.785 | 17.8 % found; 0.39 % wrong, 0.15 % beyond 0.1 mm: the purest green measured, and sparse |
| Red at 0.245 | 12.7 % found; 0.07 % wrong |
| Consensus labels (8 symmetries) | green where every view ≥ 0.75: 30.9 % (held out 31.6 %), 0.3 % real errors; red where none > 0.29: 26.6 % (27.7 %) |

**Online validation** (Paris 4 w02; balanced accuracy / BCE): 5k 0.834 / 0.370, 10k 0.894 / 0.382, 15k 0.901 / 0.364,
20k 0.908 / 0.364, 25k 0.901 / 0.341. At the stop the learning rate was still 64 % of its peak; checkpoints 20k and 25k
score alike on the held-out items (0.340 / 0.338 with D's views), and a resume towards 60k was estimated at +0.01 to
+0.015 (`reports/d1_eval.md`).

**Where it is weaker:** the 0139 survey render (0.190 against D's 0.267). More views beyond its 20 (36, 56 or 207),
unions, medians and learned combinations of its views do not beat their mean held out; a weight average of D and D1
fails (0.30–0.32: two separate runs, not one basin).

**Using it.** D1 reads through the same engine as D (`arch: r3d50`); `approach.yaml` here holds the reading and rules it
is delivered with. The pipeline's `config/iteration.yaml` carries the same entry as an optional approach: out of the
default grid (A–E, F), read beside them on a sample whose `pipeline.yaml` names D1 ([`../../RUNBOOK.md`](../../RUNBOOK.md) §4). Its fine-tune keeps its
training augmentation (`--augmentation curated --geom-aug default`, [`../../fine_tuning/README.md`](../../fine_tuning/README.md) §4).

Records: `records/` (`train_config.json`, `ink9um_run.json`, `data_check.json`, `sampling_observed.json`,
`validation_metrics.jsonl`, `best_checkpoint.json`; `selection/`: `top.json` (the chosen model and views),
`models.json`, `search.json`), `reports/` (`d1_eval.md`: every model and reading scored; `d1_lean.*`,
`sentinel_d1.json`: the first evaluation of checkpoints 15k and 25k with the 4-pass, another protocol). `checkpoints/`:
every 5k checkpoint 5k–25k (weights only) and 25k complete, to resume the run towards 60k. The augmentation's evidence:
[`../../SUPPLEMENTARY.md`](../../SUPPLEMENTARY.md) §7 (records in
`code/ink_detection/ink9um_train/experiments/contact_flatten_aug/results/`). Licence: CC BY-NC 4.0; the network's code
MIT (`LICENSE`).
