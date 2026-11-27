# prod1-w256: the production run with a 256-px input window

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Question.** prod1 reads 128 × 128 px at 9.6 µm (1.23 mm of papyrus). Does a 256 × 256 px window (2.46 mm) find
measurably more ink on coarse scans, without inventing ink?

**One run, one change.** prod1-w256 is prod1 with the in-plane window doubled. The data, splits, sampling quotas,
augmentation, optimiser, schedule, 40k stop, checkpoints and selection rule are prod1's.

What the window changes:
- **The input.** Each training patch holds 4× the area. The trainer cuts its patches from the same items and labels,
  so it covers the same data with larger windows.
- **The network.** The official network sizes itself from the patch size (nnU-Net-style autoconfiguration). At 256 px
  it has one more encoder stage: 47.9 M parameters against 34.5 M, and a larger receptive field.
- **The patch index.** It is cut for 256 px windows and kept in `patch_cache_p256.json`.

## Why: how much less a coarse scan holds

| Model | Pitch | Window | Depth read | Voxels per window | Papyrus area |
|---|---|---|---|---|---|
| Official fine-scan model (arXiv 2606.29085) | 2.4 µm | 256 px = 0.61 mm | 62 layers, 149 µm | 4.06 M | 0.38 mm² |
| prod1 | 9.6 µm | 128 px = 1.23 mm | 17 layers, 163 µm | 0.28 M | 1.51 mm² |
| **prod1-w256** | 9.6 µm | 256 px = 2.46 mm | 17 layers, 163 µm | 1.11 M | 6.04 mm² |

- At 9.6 µm each mm² of papyrus has 16× fewer pixels in-plane and 4× fewer layers, so 64× fewer voxels.
- prod1 sees 4× the fine model's area from 15× fewer voxels.
- A stroke (0.2–0.5 mm wide) spans 20–50 px. At this pitch its ink signal per pixel is faint, so evidence has to be
  gathered along the stroke and its surroundings.
- At 256 px the window holds 3.7× fewer voxels than the fine model's, over 16× its area. That is about one letter
  (letters here are about 2–4 mm).

## Evidence that more context helps

- **Our variant study (ink_detection_iteration/consensus, official models trained at 128 px).** Inference on 192 / 256
  px tiles gained +0.029 / +0.035 AP on the clean survey objects. The models were never trained to use the extra
  context: the gain came from steadier per-tile normalisation (robust MAD and InstanceNorm are computed per tile) and
  fewer tile-border pixels. A model trained at 256 px can learn to use the context as well.
- **nnU-Net (Isensee et al.).** It gives patch size priority over batch size, because context drives segmentation
  quality.
- **Multi-resolution histopathology networks** (HookNet, van Rijthoven et al. 2021; Schmitz et al. 2021).
  Segmentation of structures whose meaning depends on their surroundings improves with field of view.
- **Effective receptive field** (Luo et al. 2017). A CNN uses a Gaussian-weighted fraction of its theoretical field,
  and that fraction grows with training. A larger training window lets it grow.
- **What the ×0.7 shrink was.** The variant study traced most of the ×0.7 in-plane shrink's gain to sharpness, not
  context: survey scans are blurrier than pooled fine scans. prod1 already trains on real coarse scans for that.
  prod1-w256 tests the context part on its own.

## Hallucination: the risk and how it is measured

**The risk.** A window that holds a whole letter lets the model learn stroke and letter shapes. It could then
complete strokes it cannot see. The prize rules ask for evidence that text is not hallucinated.

**What already limits it:**
- The augmentation applies all 8 rotations and mirror images of the window, so the model cannot learn letter
  orientation, only orientation-free stroke shapes.
- Inference averages overlapping windows, and the consensus combines models and readings. Both suppress random
  inventions.
- Neither removes a systematic prior: every window would complete the same way. So the prior is measured, not assumed
  away.

**The probes** (`src/ink9um_train/compare.py`, `ink9um prod compare`), run on every model on identical test pixels:

1. **Detection.**
   - Ink found at FPR 0.5 % (TPR on the scored pixels), with a paired 1 mm block-bootstrap SE.
   - The label-free decoy cut at nominal FDR 1 % / 5 %: its TPR and true FDR. The decoy is the depth-reversed
     reading, a null with the same textures.
   - Together these cover ink detected correctly and no-ink rejected correctly at operating points a reader uses.
2. **Halo ratio.** At each item's FPR-0.5 % threshold:
   - the false-positive rate on supervised no-ink pixels 0.1–0.5 mm from labelled ink;
   - divided by the rate on no-ink pixels ≥ 1 mm away.

   A model that extends or completes strokes from context marks false ink right beside real ink. The 0.1 mm inner
   bound skips label-edge disagreement. Blur makes the ratio exceed 1 for every model, so it is read relative to
   prod1, not in absolute terms.
3. **Erased-stroke completion index** (a counterfactual input test).
   - **The edit:** on each test item, up to 150 discs of radius 0.25 mm are centred on labelled strokes (≥ 30 % ink,
     ≥ 1.5 mm apart). Each gets the CT, all layers, of a disc of blank papyrus from the same item (no ink within
     1 mm), with a 3-px raised-cosine edge.
   - **The inference:** plain forward inference on the original and the erased render.
   - **The score:** ranks among the item's far no-ink pixels, so 0.5 is blank level. The index is
     (rank after − 0.5) / (rank before − 0.5), the share of the ink response that remains once the evidence is gone.
   - **Reading it:** a model that reads evidence falls to blank level. One that hallucinates from context keeps the
     disc lit.

**References read beside the two models:** the official early weight averages (steps 10k–30k of seeds 42 and 43, the
current zero-shot bar) and r1, all with the 4-pass. They are read on the same test items, so the probes have a
baseline.

## How the two models are compared (fixed before the results)

- **Each run picks its own model.** Same rule, same validation object, `ink9um prod select`: checkpoints every 5k to
  40k and weight averages, plain and 4-pass, ink found at FPR 0.5 % on PHerc0500P2's coarse render, ties to the
  10k–30k average.
- **Then one comparison** (`ink9um prod compare --name prod1_vs_w256 --model prod1=…@reading --model w256=…@reading
  --refs`) on the test items: Fragment 6, the official regions, the 0009B / 0841 blocks, fine and coarse.
- **prod1-w256 counts as better** when both hold:
  - it finds more ink at FPR 0.5 % than prod1 on the coarse test items, beyond the paired bootstrap SE on most of
    them;
  - its hallucination probes are not worse: completion index at most prod1's + 0.1, and halo ratio at most 1.5×
    prod1's, on those items.
- A gain with worse probes is reported as a trade-off and not adopted blind. Close results (within SE) mean no
  measurable improvement, and prod1 stays.

## Running it, and keeping the two runs apart

| | prod1 | prod1-w256 |
|---|---|---|
| GPU | RTX 4090, ~30 CPUs | RTX 4090, 28 CPUs |
| Data | the prepared data, restored and size-checked | the same, restored separately |
| Command | `ink9um prod train --run prod1` | `ink9um prod train --run prod1-w256 --patch 256 --compile` |
| Window, batch | 17 × 128 × 128, 64 | 17 × 256 × 256, 64 |
| Run folder | `$INK9UM_RUNS/prod1/` | `$INK9UM_RUNS/prod1-w256/` |
| Patch index | `patch_cache.json` | `patch_cache_p256.json` |

- **Code.** One code base. The window is a run option (default 128, prod1's), so deploying it never changes prod1.
  `train_config.json` and `ink9um_run.json` record each run's window, batch, accumulation and data split.
- **No cross-contamination.**
  - The boxes share no storage.
  - Each run trains and selects on its own box, from identical data, with the same validation object.
  - Neither selection sees the other run.
  - The test items enter only the final comparison, once, after both choices are made.
- **Speed.** Nothing below changes what is trained. prod1 ran the same augmentation graph on CPU data workers,
  without `--compile`.
  - **Augmentation on the GPU** (`augment.py`). The data workers only read the crops. Each batch is normalised and
    augmented on the GPU before the forward pass, with per-sample parameters. Evidence:
    - each transform equals the official one at the same parameters (`tests/test_augment.py`, CPU and GPU);
    - on 200 real training patches the normalisation is bit-identical to the official CPU one, and the labels match
      exactly.
    The random draws differ from a CPU run's; the distributions are the official ones. Cost: ~26 ms of GPU per batch.
    The data wait per step fell from ~250 ms (CPU workers, the limit) to 0.4 ms.
  - **Compiled network** (`--compile`). The network is compiled in place (`torch.compile` through
    `nn.Module.compile`), with the same parameters, state-dict keys and checkpoints. Measured on box B:
    - 350 ms per GPU step instead of 757 (×2.17).
    - Against an fp32 forward, the compiled fp16 network deviates as much as the eager fp16 one: mean 5.0e-3 logits
      both, sign agreement 99.79 % vs 99.78 %. The difference is fp16 rounding, not a change of model.
    - The compiler runs in-process (`TORCHINDUCTOR_COMPILE_THREADS=1`). Its default pool of ~28 compiler
      subprocesses pushed box B past its 120 GiB RAM limit.
  - **Result:** 2.58 steps/s, measured over 3 minutes.
    - The GPU is 94–100 % busy.
    - All 22 data workers together use 0.8 of a CPU core; RAM is ~20 GiB.
    - 40k steps take ~4.4 h, against ~16 h at 0.7 steps/s with the official CPU pipeline.
  - **History of the run.** The run trains from step 0, started 17:29 UTC on 2026-10-01. Earlier starts tried CPU-side
    speed-ups and were stopped before their first checkpoint, so nothing of them enters the model.
- **Cost.** A 256 px patch has 4× the pixels of a 128 px one: 47.9 M parameters and ~4× the GPU work per step.
- **Fallback, if memory runs short.** Micro-batches of 32 with gradient accumulation to 64 (`--micro-batch 32`):
  - The trainer counts micro-batches and steps the schedule per update, so the optimisation matches batch 64.
  - The only change is integer quotas per 32 patches, which moves one patch per 64 from 0841 to Paris 4.

## Results (2026-10-01)

### What both runs trained on (the prod1 layout, identical data)

- **Train:** the official ink_9um corpus (29 representations); PHerc0841 ×3 and PHerc0009B fine, each without a ~30 %
  test block and its 2 mm gap; Fragments 1–5; 9 official coarse renders of the labelled surfaces; 6 Diamond 7.91 µm
  renders (1667 w013 / w018 / w023 / w031, Paris 4 w00 / w09; model-check AUC ≥ 0.75). About 185 cm² of supervised
  fine papyrus, plus the coarse and Diamond representations.
- **Validation (selection), never trained:** PHerc0500P2, one surface of 2.22 cm², fine and coarse.
- **Tests, never used for a choice:** 6.32 cm² of unique papyrus.
  - Fragment 6: 387 mm².
  - The three official regions: 0139 w016, 0814 46527, 1667 w029, 66 mm².
  - The 0009B block: 77 mm².
  - The three 0841 blocks: 102 mm².
  - 14 scored items with the coarse versions.
- **Recipe:** the official aligned21_hybrid_3d2d recipe and quotas, the r1 augmentation, a cosine over 104,167 steps
  stopped at 40k, a checkpoint and online validation every 5k.

| | prod1 (128 px) | prod1-w256 (256 px) |
|---|---|---|
| Window | 17 × 128 × 128 (1.23 mm), 34.5 M parameters | 17 × 256 × 256 (2.46 mm), 47.9 M parameters |
| Trained | box A, 12:25–15:43 UTC, augmentation on CPU workers, eager | box B, 17:29–21:51 UTC, augmentation on the GPU, compiled |
| Speed | 4.4–5 steps/s | 2.58 steps/s |
| Passes over its patch set by 40k | ~11 (234,012 patches) | ~40 (63,869 patches) |
| Archive | the run's archive | deleted 2026-10-02 (superseded by the all-data refit, `../all1_refit/README.md`); small records in `records/` |

### Online validation (0500P2, 32 batches, threshold 0.5; the windows' pixels differ, so not paired)

| Step | Balanced acc. 128 / 256 | Val loss 128 / 256 | BCE 128 / 256 | TPR 128 / 256 | TNR 128 / 256 |
|---|---|---|---|---|---|
| 5k | 0.611 / 0.739 | 0.597 / 0.558 | 0.567 / 0.491 | 0.281 / 0.556 | 0.940 / 0.922 |
| 10k | 0.702 / 0.735 | 0.579 / 0.554 | 0.515 / 0.455 | 0.479 / 0.516 | 0.924 / 0.955 |
| 15k | 0.698 / 0.737 | 0.573 / 0.551 | 0.490 / 0.447 | 0.429 / 0.518 | 0.967 / 0.956 |
| 20k | 0.726 / 0.730 | 0.567 / 0.555 | 0.479 / 0.443 | 0.498 / 0.494 | 0.954 / 0.966 |
| 25k | 0.685 / 0.755 | 0.575 / 0.559 | 0.471 / 0.464 | 0.393 / 0.598 | 0.976 / 0.912 |
| 30k | 0.720 / 0.757 | 0.570 / 0.557 | 0.466 / 0.453 | 0.487 / 0.587 | 0.953 / 0.927 |
| 35k | 0.706 / 0.730 | 0.568 / 0.560 | 0.463 / 0.446 | 0.440 / 0.514 | 0.973 / 0.947 |
| 40k | 0.748 / 0.755 | 0.566 / 0.559 | 0.464 / 0.453 | 0.567 / 0.591 | 0.928 / 0.918 |

The 256-px run has a lower loss and BCE at every checkpoint. It is flat from ~10k (loss 0.551–0.560), while the
128-px run improves slowly to 40k.

### Selection (`ink9um prod select`): ink found at FPR 0.5 % on 0500P2's coarse render (block-bootstrap SE)

| Candidate | 128 plain | 128 4-pass | 256 plain | 256 4-pass |
|---|---|---|---|---|
| ckpt 5k | 0.046 | 0.073 | 0.189 | 0.257 |
| ckpt 10k | 0.146 | 0.218 | 0.240 | 0.291 |
| ckpt 15k | 0.249 | 0.297 | 0.313 | 0.322 |
| ckpt 20k | 0.270 | 0.320 | 0.259 | 0.314 |
| ckpt 25k | 0.236 | 0.284 | 0.338 | 0.329 |
| ckpt 30k | 0.280 | 0.297 | 0.242 | 0.322 |
| ckpt 35k | 0.314 | 0.312 | 0.285 | 0.308 |
| ckpt 40k | 0.282 | 0.292 | 0.232 | 0.300 |
| average 5k–20k | 0.165 | 0.263 | 0.299 | 0.317 |
| average 10k–30k | 0.276 | 0.322 | 0.337 | **0.374 ± 0.044** |
| average 10k–40k | 0.287 | 0.333 | 0.317 | 0.372 |
| average 20k–40k | 0.311 | 0.341 | 0.324 | 0.348 |
| greedy average | 0.322 | **0.347 ± 0.038** (20k, 35k, 40k) | 0.348 | 0.362 (25k, 15k, 30k, 35k) |

- **Chosen:**
  - **prod1:** the greedy average of 20k / 35k / 40k, read with the 4-pass. Production cut: nominal decoy FDR
    2 % (true FDR 3.2 %, 27.5 % of the ink).
  - **prod1-w256:** the average of 10k–30k, read with the 4-pass (the pre-registered default, also the best).
    Production cut: nominal decoy FDR 5 % (true FDR 4.3 %, 35.4 % of the ink).
- **Averages beat single checkpoints** by 0.03–0.05 in both runs.
- **The 4-pass helps both:** 256 px 0.337 → 0.374, 128 px 0.333 → 0.347 on their best averages.
- **For 256 px the useful window is 10k–30k:** adding 35k / 40k changes nothing, and dropping the early part loses
  (20k–40k: 0.348).
- **For 128 px the late checkpoints matter:** its best averages hold 20k–40k.

### Tests (never used for a choice): ink found at FPR 0.5 % (block-bootstrap SE), each model's chosen reading

| Test item | prod1 | prod1-w256 | official seed 42 avg | official seed 43 avg | r1 (95k) |
|---|---|---|---|---|---|
| Fragment 6 | 0.267 ± 0.035 | **0.327 ± 0.032** | 0.098 | 0.130 | 0.359 * |
| Region 0139 w016 | **0.132 ± 0.057** | 0.072 ± 0.073 | 0.108 | 0.138 | 0.181 |
| Region 0814 46527 | 0.365 ± 0.141 | **0.395 ± 0.128** | 0.377 | 0.390 | 0.293 |
| Region 1667 w029 | 0.118 ± 0.037 | **0.215 ± 0.082** | 0.203 | 0.232 | 0.458 |
| 0009B block, fine | 0.363 ± 0.092 | **0.498 ± 0.144** | 0.191 | 0.210 | 0.675 * |
| 0009B block, coarse (8.64 µm) | 0.449 ± 0.058 | **0.488 ± 0.110** | 0.261 | 0.222 | 0.536 * |
| 0139 w016, coarse | **0.246 ± 0.081** | 0.054 ± 0.070 | 0.138 | 0.141 | 0.232 |
| 0814 46527, coarse | 0.334 ± 0.126 | **0.390 ± 0.127** | 0.339 | 0.357 | 0.343 |
| 0841 ag0144552896, fine | 0.355 ± 0.058 | **0.379 ± 0.064** | 0.239 | 0.382 | 0.674 * |
| 0841 ag0144552896, coarse | **0.348 ± 0.068** | 0.344 ± 0.084 | 0.151 | 0.200 | 0.427 * |
| 0841 ag0174252405, fine | **0.283 ± 0.070** | 0.279 ± 0.075 | 0.137 | 0.221 | 0.546 * |
| 0841 ag0174252405, coarse | **0.289 ± 0.064** | 0.220 ± 0.075 | 0.192 | 0.232 | 0.365 * |
| 0841 w00, fine | 0.176 ± 0.078 | **0.205 ± 0.084** | 0.207 | 0.258 | 0.516 * |
| 0841 w00, coarse | 0.218 ± 0.134 | **0.284 ± 0.106** | 0.264 | 0.405 | 0.514 * |

\* Not a fair comparison: r1 trained on these surfaces (the 0009B / 0841 blocks), and its checkpoint was picked on
Fragment 6. The fair comparisons with r1 and the official members are the three official regions.

**Reading:**
- **256 px is ahead on 10 of 14 items:**
  - Fragment 6: +0.06;
  - 1667 w029: +0.10, now level with the official averages;
  - 0009B: +0.14 fine, +0.04 coarse;
  - 0814: +0.03 / +0.06.
- **Clearly worse on PHerc0139 w016** in both representations (fine 0.07 vs 0.13, coarse 0.05 vs 0.25).
- **On the coarse (prize-format) items:** three up, two down, one level, mostly within one SE.
- **Not yet run:** the paired comparison with the hallucination probes (`ink9um prod compare`).


### How long to train: checkpoint windows and the ensemble (validation only, 2026-10-01)

`runs/window_study/window_study.md` on box B. All on PHerc0500P2 only (no test item), with the selection's protocol.
Columns: ink found at FPR 0.5 %, the paired difference to the w256 choice, AUC, AP, and the true FDR at nominal decoy
FDR 5 %. All readings are the 4-pass. The prod1 windows use its archived checkpoints (15k, 20k, 35k, 40k).

| Model (4-pass) | Coarse: ink found | Paired diff (SE) | AUC | AP | True FDR @ 5 % | Fine: ink found | Fine AUC / AP |
|---|---|---|---|---|---|---|---|
| **256: average 10k–30k** (chosen) | **0.374** | 0 | 0.895 | 0.787 | 0.043 | 0.386 | 0.902 / 0.807 |
| 256: average 10k–25k | 0.368 | −0.005 (0.011) | 0.895 | 0.788 | 0.044 | 0.388 | 0.902 / 0.807 |
| 256: average 15k–25k | 0.362 | −0.011 (0.013) | 0.886 | 0.778 | 0.086 | 0.377 | 0.895 / 0.803 |
| 256: average 15k–30k | 0.362 | −0.011 (0.010) | 0.890 | 0.779 | 0.086 | 0.380 | 0.897 / 0.802 |
| 256: average 20k–30k | 0.351 | −0.022 (0.016) | 0.887 | 0.775 | 0.087 | 0.385 | 0.899 / 0.803 |
| 256: average 10k–20k | 0.342 | −0.032 (0.016) | 0.897 | 0.787 | 0.033 | 0.390 | 0.905 / 0.808 |
| 256: checkpoint 25k | 0.329 | −0.045 (0.023) | 0.876 | 0.753 | 0.148 | 0.408 | 0.890 / 0.794 |
| **128: average 20k / 35k / 40k** (chosen) | **0.347** | −0.026 (0.028) | 0.903 | 0.788 | 0.070 | 0.395 | 0.918 / 0.822 |
| 128: average 15k / 20k / 35k / 40k | 0.341 | −0.033 (0.028) | 0.903 | 0.788 | 0.062 | 0.391 | 0.915 / 0.819 |
| 128: average 35k / 40k | 0.325 | −0.048 (0.028) | 0.902 | 0.782 | 0.139 | 0.389 | 0.920 / 0.825 |
| 128: average 15k / 20k | 0.315 | −0.059 (0.031) | 0.895 | 0.767 | 0.069 | 0.377 | 0.907 / 0.803 |
| 128: checkpoint 20k | 0.320 | −0.054 (0.032) | 0.898 | 0.768 | 0.075 | 0.375 | 0.910 / 0.803 |
| **Ensemble 256 (10k–30k) + 128 (20k / 35k / 40k)** | 0.370 | −0.004 (0.016) | **0.909** | **0.800** | 0.057 | **0.420** (+0.034, SE 0.020) | **0.919 / 0.829** |

**Reading:**
- **256 px can stop at 25k:**
  - the 10k–25k average equals 10k–30k on every measure (ink found −0.005 ± 0.011; AUC, AP and calibration equal);
  - a window ending at 20k loses (−0.032, two SEs), and so does dropping 10k–15k (15k–25k / 20k–30k: −0.01 to −0.02,
    and the decoy cut miscalibrates to 8–9 % true FDR).
- **128 px needs its late checkpoints:** a window ending at 20k loses 0.03 on coarse and in AP. Its best combination
  holds 20k–40k.
- **The two windows differ less than the 0.5 %-FPR figure suggests:**
  - coarse: 256 finds more ink at the strict end (0.374 vs 0.347), while AUC and AP are equal or slightly better for
    128;
  - fine: 128 is slightly ahead (0.395 vs 0.386; AUC 0.918 vs 0.902);
  - the 256 model's decoy cut is better calibrated (true FDR 4.3 % vs 7.0 % at a nominal 5 %).
- **The ensemble of the two is the best overall:**
  - fine: +0.034 ink found (1.7 SE), the best AUC and AP;
  - coarse: the best AUC and AP, at equal ink found.

  The two windows make different errors, so combining them helps; that argues for training both.
