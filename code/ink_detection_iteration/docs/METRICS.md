# Metrics

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

Every measurement behind the five approaches of iteration 0 — **A**, **B**, **C**, **D** and **E** (their mean) — and the alternatives they were
chosen over: what was measured, on which data, and what was decided. Chosen settings are in **bold**. Each number
names its source (§8); nothing here is re-measured.

## 1. The evaluation data: the sentinel

Eight labelled items held out from the training of all four production models (the "sentinel" of
`../ink_detection/ink9um_train`). Seven of them come from scrolls whose other surfaces were trained on; Fragment 6 is
the only object no model saw any part of.

| Item | Format | Pitch | Scored | Ink | Held out from |
|---|---|---|---|---|---|
| Fragment 6 | fragment, fine scan pooled | 9.596 µm | 387.4 mm² | 12 % | every model |
| PHerc0139 w016 | official validation region, 2.4 µm scan pooled | 9.596 µm | 16.4 mm² | 23 % | every model |
| PHerc0814 46527 | official validation region, pooled | 9.596 µm | 14.8 mm² | 37 % | every model |
| PHerc1667 w029 | official validation region, pooled | 9.596 µm | 35.2 mm² | 23 % | every model |
| PHerc0139 w016 | **survey-scan render (the prize scans' format)** | 9.362 µm | 16.5 mm² | 23 % | every model |
| PHerc0814 46527 | **survey-scan render** | 9.362 µm | 14.9 mm² | 37 % | every model |
| Paris 4 w02 | fine scan pooled | 9.596 µm | 436.2 mm² | 24 % | A, B, C, D (the all1 models) |
| Paris 4 w02 | Diamond (DLS) render | 7.91 µm | 355.3 mm² | 24 % | A, B, C, D |

255 mm² of labelled ink and 1,008 mm² of labelled no-ink papyrus in all; three large items (Fragment 6, Paris 4 w02
fine and Diamond) hold 90 % of the ink. Nothing here is at 8.64 µm (PHerc0800, 0175A, 1218). Items are text-dense
(12–37 % ink); prize sheets hold far less.

## 2. All approaches at a glance

Detection: ink found at FPR 0.5 % on the sentinel (per item, the threshold that marks 0.5 % of the labelled no-ink;
the share of the labelled ink above it), the mean over the 8 items ± paired block-bootstrap SE. Labels: the automatic
labels' rules at their thresholds on the same 8 items (found = mean share of the class over the items; wrong = pooled
share of the marks that are the other class). A pass is one inference over the sheet per depth direction.

| Approach | Model, reading | Ink found at FPR 0.5 % (8 items) | AUC / AP (item mean) | Decoy cut: true FDR at nominal 1 % | Auto ink (green): found / wrong | Auto no ink (red): found / wrong | Status |
|---|---|---|---|---|---|---|---|
| **A** | `ink9um_all1-w256` ckpt 35k; plain + 180° (2) | **0.323 ± 0.029** | 0.905 / 0.798 | 4.7 % | **≥ 0.75**: 24.0 % / 1.13 % | **≤ 0.28**: 16.0 % / 0.21 % | **production: fine-tuned every iteration; its rules make the automatic labels** |
| **B** | `ink9um_all1-p128` ckpt 35k; plain + 180° (2) | 0.282 (screen) · 0.279 ± 0.029 with the 4-pass | 0.889 / 0.760 (4-pass) | – | **≥ 0.743**: 9.8 % / 0.57 % | **≤ 0.307**: 11.9 % / 0.22 % | **production: frozen, shown in the grid** |
| **C** | `ink9um_all1-w256-pt1` average 20k–30k; 180° + vertical flip (2) | **0.363 ± 0.029** | 0.903 / 0.798 | 3.0 % | **≥ 0.765**: 24.4 % / 1.21 % | **≤ 0.27**: 14.5 % / 0.01 % | **production: frozen, shown in the grid** |
| **D** | `ink9um_all1-r3d50` greedy average 5k + 20k + 25k (the PHerc. 1667 network trained like A); plain + depth ×1.25 / in-plane ×0.8 + 180° (3) | **0.381 ± 0.034** (vs A +0.058 ± 0.024, vs C +0.018 ± 0.021) | 0.896 / 0.780 | 9.1 % | **≥ 0.75**: 20.9 % / 1.18 % ¹ | **≤ 0.26**: 6.8 % / 0.00 % ¹ | **candidate (2026-10-11): frozen, shown in the grid** |
| **E** | no model: the mean of A, B, C and D's probabilities (2026-10-12), their readings (9) | **0.364** (A on the same pixels 0.323; +0.041 ± 0.018) ² | 0.924 / 0.825 ² | 9.4 % ² | **≥ 0.70**: 40.6 % / 1.9 % ² | **≤ 0.30**: 31.6 % / 0.14 % ² | **production (2026-10-12): shown in the grid, never fine-tuned** |
| **D1** | `ink9um_all1-r3d50-geom` average of 20k + 25k (D trained with the geometric, contact and ink augmentations); the mean of 20 views (20) | **0.361 ± 0.030** ³ | 0.914 / 0.810 | – | **≥ 0.785**: 17.8 % / 0.39 % ³ | **≤ 0.245**: 12.7 % / 0.07 % ³ | **optional (2026-11-12): read on a sample that names it** |
| A, best reading | ckpt 35k; plain + 90° (2) | 0.343 ± 0.030 | 0.905 / 0.796 | – | – | – | found after A's choice; not used |
| 256 px greedy average | 20k + 30k + 35k; plain + ×0.7 + 180° (3) | 0.336 ± 0.029 | – | 5.3 % | – | – | stored as ink9um_train's "pipeline B"; not run here |
| Ensemble | 256 px average 20k–40k + 128 px ckpt 35k; plain + ×0.7 + 180° (6) | 0.339 ± 0.031 | – | 8.3 % | – | – | best point estimate of A's search; within noise at 3× the cost |
| A + B averaged | for labels; plain + ×0.7 + 180° (6) | – | – | – | ≥ 0.740: 11.8 % / 0.44 % (held-out scrolls) | – | the label study's best ink approach, holding 98 % on every held-out scroll (§5.3); not used |
| 128 px average 30k–60k | 4-pass (4) | 0.260 ± 0.032 | – | – | – | – | the 128-px run's planned model; not used |
| DinoVol (`final_model`) | one pass | 0.151 (3 items: Fragment 6 0.158, 0139 survey 0.025, 0814 survey 0.271) | 0.889 / 0.568 (Fragment 6) | – | – | – | removed: fails on survey scans |
| Official `ink_9um` seeds 42 / 43 | averages of 10k–30k, 4-pass | 0.187 / 0.211 (the same 3 items) | – | – | < 0.1 % of the ink at 98 % precision | – | removed (2026-10-05) |

³ D1 as delivered, from its evaluation (`../ink_detection/ink9um_train/experiments/d1_eval/`) on the protocol of the release's SUPPLEMENTARY.md §2 (forward reading, each part's own render; found and wrong pooled over the items), at its own thresholds by C's rule. Its first, lean evaluation (checkpoint 25k, the 4-pass, D's thresholds: 0.333 ± 0.027) is in `../ink_detection/ink9um_train/experiments/all1_r3d50_geom/`.

² E's numbers come from `../ink_detection/ink9um_train/experiments/ensemble_labels/` (approach E), on depth_search's re-rendered items (the sentinel's scored pixels within each render box), with A measured on the same pixels: 0.323, 0.910 / 0.807, 4.9 %, green 30.8 % / 1.5 %, red 23.6 % / 0.33 % (found = the share of all labelled ink or no ink, pooled in mm²).

¹ D's label numbers come from its own evaluation (`../ink_detection/ink9um_train/experiments/all1_r3d50/README.md`), on
the sentinel's scored pixels, not the label study's. On those same pixels A's are green 26.0 % / 1.32 % and red 16.9 % /
0.29 %, C's 25.6 % / 1.21 % and 14.7 % / 0.02 %. Compare D with those, not with the A, B, C rows here. As in the rest
of this table, *found* is the mean over the 8 items and *wrong* is pooled over all their pixels. The item mean of the
wrong share, the other summary of the same marks, is 2.35 % for D's green (A 3.95 %) and 0.00 % for its red (A 0.18 %):
the numbers `config/iteration.yaml` quotes in D's comments. Pooled, D's green finds 32.2 % of the ink.

The detection numbers rank pixels within each item (one threshold per item). The label numbers use one absolute
probability threshold for every item. The two can disagree: C ranks best within an item, but its probabilities run
higher and shift more between scrolls, so it needs stricter thresholds than A (§5.2).

## 3. Detection on the sentinel, per item

Ink found at FPR 0.5 %:

| Approach | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | w02 fine | w02 Diamond | mean (8) |
|---|---|---|---|---|---|---|---|---|---|
| **A** (plain + 180°) | **0.364** | 0.220 | 0.221 | 0.167 | 0.251 | 0.324 | 0.590 | 0.445 | 0.323 ± 0.029 |
| **B** (4-pass) | 0.265 | 0.184 | 0.320 | 0.090 | 0.173 | 0.319 | 0.528 | 0.354 | 0.279 ± 0.029 |
| **C** (180° + vertical flip) | 0.320 | 0.211 | 0.368 | **0.277** | **0.311** | 0.399 | 0.615 | 0.400 | 0.363 ± 0.029 |
| **D** (plain + depth ×1.25 + 180°) | 0.268 | **0.317** | **0.452** | 0.178 | 0.278 | **0.408** | **0.634** | **0.510** | **0.381 ± 0.034** |
| **D1** (average 20k + 25k, mean of 20) ³ | 0.282 | 0.302 | 0.394 | 0.221 | 0.191 | 0.333 | 0.652 | 0.513 | 0.361 ± 0.030 |
| **E** (the mean of A–D) ² | 0.349 | 0.250 | 0.401 | 0.171 | 0.225 | 0.420 | 0.636 | 0.460 | 0.364 (A on the same pixels: 0.359, 0.207, 0.239, 0.176, 0.276, 0.311, 0.583, 0.436; 0.323) |

B was scored per item only with the 4-pass reading (the all1 sentinel); as run here (plain + 180°) only the screen's
mean exists (0.282, rank 112 of 276).

AUC / AP:

| Approach | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | w02 fine | w02 Diamond |
|---|---|---|---|---|---|---|---|---|
| **A** | 0.915 / 0.729 | 0.939 / 0.805 | 0.885 / 0.818 | 0.890 / 0.724 | 0.864 / 0.726 | 0.846 / 0.798 | 0.976 / 0.936 | 0.922 / 0.852 |
| **B** (4-pass) | 0.902 / 0.648 | 0.894 / 0.714 | 0.900 / 0.860 | 0.886 / 0.716 | 0.864 / 0.666 | 0.813 / 0.779 | 0.956 / 0.896 | 0.896 / 0.802 |
| **C** | 0.932 / 0.726 | 0.922 / 0.761 | 0.887 / 0.837 | 0.901 / 0.773 | 0.891 / 0.749 | 0.788 / 0.753 | 0.979 / 0.943 | 0.921 / 0.844 |

The label-free cut (the depth-reversed reading as the decoy, nominal FDR 1 %), true FDR on the labels:

| Approach | Frag. 6 | 0139 region | 0814 region | 1667 w029 | 0139 survey | 0814 survey | w02 fine | w02 Diamond | mean |
|---|---|---|---|---|---|---|---|---|---|
| **A** | 4.4 % | 8.2 % | 1.4 % | no detection | 3.2 % | 0.0 % | 10.7 % | 4.6 % | 4.7 % |
| **C** | 4.6 % | 6.9 % | 0.4 % | no detection | 0.0 % | 0.2 % | 4.9 % | 4.3 % | **3.0 %** |

- **D** finds the most ink at FPR 0.5 % on five of the eight items, but less than A and C on Fragment 6 and less
  than C on the 1667 region and the 0139 survey render. Over the whole range it ranks a little worse (AUC 0.896, AP
  0.780, item means), and its label-free cut is the least reliable (true FDR 9.1 % at nominal 1 %). Its pipeline (a
  greedy weight average) was chosen on these items; its averages planned before any score tie A's.
- **In ink area** A and C are level: 118.6 and 117.7 mm² of the 255 mm² found at FPR 0.5 % (5.0 mm² of false ink
  each). C's gain is on the five small ESRF items (10 % of the ink); A is ahead on Fragment 6 and the Diamond render.
- **At the label-free cut** C marks 114.4 mm² of ink with 5.6 mm² false (precision 95.4 %), A 124.6 mm² with 11.8 mm²
  false (91.4 %).
- **False ink next to strokes** (no-ink pixels 0.1–0.5 mm from labelled ink marked at the FPR-0.5 % threshold):
  0.0–0.4 % for A, B and C. Strokes do not bleed.
- **The cut's calibration varies by scroll:** nominal 1 % means 0–21 % true FDR per item across the models (worst on the
  0139 items and w02 fine, where the reversed reading does not mimic the real false positives).

## 4. How the models and readings were chosen

**Training (`../ink_detection/ink9um_train`, phase 2 "all1").** The official recipe (ScrollPrize/villa
`aligned21_hybrid_3d2d`, commit 542c6dea: `vesuvius_unet_3d_stem_2d`, 17 layers, BCE with label smoothing 0.5 + Dice,
SGD lr 0.01 cosine, batch 64) on every usable label except the sentinel:

| Group | Batch quota (of 64) | Supervised area |
|---|---|---|
| PHerc0139 (official corpus + survey renders) | 20 | 13.2 cm² |
| PHerc1667 (official corpus + Diamond renders) | 14 | 48.7 cm² |
| Paris 4 (official corpus + Diamond renders, w02 held out) | 7 | 157.2 cm² |
| PHerc0814 | 2 | 0.7 cm² |
| Fragments 1–5 | 6 | 23.0 cm² |
| PHerc0841 ×3 | 5 | 6.8 cm² |
| PHerc0009B | 6 | 5.1 cm² |
| PHerc0500P2 | 4 | 4.5 cm² |

Held-out areas are cut from training with a 2 mm gap; a same-papyrus guard removes other segments tracing them.

- **The window: 256 px won.** Phase 1 trained both windows on the same data (validation object PHerc0500P2):
  256 px 0.374 against 128 px 0.347 on its coarse render. In phase 2 the best 128-px model reached 0.288, the 256-px
  0.333 (4-pass). The 128-px run plateaued by ~35k steps (35k 0.279; 40k–60k 0.25–0.27).
- **A's pipeline: the one-standard-error rule** over 276 model × view pipelines: the quickest within one paired SE of
  the best.

  | Passes | Best pipeline at that cost | Ink found | Best − this | True FDR at nominal 1 % |
  |---|---|---|---|---|
  | 1 | 256 px ckpt 35k, plain | 0.306 ± 0.029 | +0.032 ± 0.021 | 4.6 % |
  | **2** | **256 px ckpt 35k, plain + 180° (A)** | **0.323 ± 0.029** | **+0.016 ± 0.017** | **4.7 %** |
  | 3 | 256 px greedy average, plain + ×0.7 + 180° | 0.336 ± 0.029 | +0.003 ± 0.011 | 5.3 % |
  | 4 | 256 px greedy average, 4-pass | 0.333 ± 0.030 | +0.006 ± 0.013 | 7.7 % |
  | 6 | 256 px average 20k–40k + 128 px ckpt 35k, plain + ×0.7 + 180° (best) | 0.339 ± 0.031 | 0 | 8.3 % |

  Everything from 2 to 6 passes is within noise; the cheaper pipelines have the better-calibrated cut. With 1–2 views
  single late checkpoints beat weight averages; with 3+ views the averages lead. Views help (+0.058 for the 256-px
  model from plain to plain + ×0.7 + 180°); adding the 128-px model to the 256-px one does not, once views are used.
- **C: pretraining helps, by the rule fixed beforehand** (`../ink_detection/ink256_pretraining`). The pretraining
  `pt1`: masked reconstruction on m7-fitted flattened sheets of 41 official volumes (27 survey scans, 14 fine scans at
  level 2; 17,234 cm²; the sentinel's surfaces excluded with a 2 mm margin), 21,890 steps; then A's recipe and data,
  30k steps. Its pick among 45 readings: the 20k–30k weight average, 180° + vertical flip.

  | Comparison (paired, mean of 8) | C side | A side | Difference |
  |---|---|---|---|
  | **Rule: C's pick vs A's production pipeline** | 0.363 | 0.323 | **+0.040 ± 0.019 (2.1 SE)** |
  | Both read plain + 180° | 0.354 | 0.323 | +0.031 ± 0.018 |
  | Best 1-view of each | 0.345 | 0.318 | +0.027 ± 0.019 |
  | Plain vs plain | 0.328 | 0.306 | +0.022 ± 0.018 |
  | Best 2-view of each (the strictest) | 0.363 | 0.343 | +0.020 ± 0.017 |

- **B** is the 128-px run's best single checkpoint (35k), read with A's views. It is in the grid as a second opinion
  with a smaller window (1.23 mm against 2.46 mm), not as a better detector.
- **Optimism:** every choice above was made on the sentinel itself (8 items, ~9 cm²). The absolute numbers are
  optimistic and the order among close pipelines is noise; the large effects (views help, 256 px beats 128 px,
  pretraining helps on the ESRF items) are robust.

## 5. Automatic labels: the rules

**The rules** (`approaches.certain_tiers`): the approach's probability (the mean of its forward views) smoothed by a
Gaussian of 0.05 mm, at or above *green* = almost certainly ink, at or above *orange* = very likely ink (shown, never
a label); its maximum within ± 0.27 mm at or below *red* = almost certainly not ink. Since 2026-10-08 the rules read
the sheet's own surface only: the smoothing averages sheet pixels, red needs at least half of its ± 0.27 mm window
on the sheet, and cells the extraction filled over holes are left out — the items they were measured on have no
holes, so the thresholds hold. The automatic labels come from these rules (`--auto`, `--auto-models`): red by
default, capped at 3 × the ink; green on request; both only where the whole ± 0.27 mm square is the sheet.

### 5.1 A, B and C at their thresholds, on the 8 sentinel items

Found / wrong (worst item's wrong share), marked / wrong area:

| Tier | Approach | All 8 items | Prize format (2 survey renders) | Other ESRF (Fragment 6, 3 regions) | Paris 4 w02 (fine, Diamond) |
|---|---|---|---|---|---|
| Green | **A ≥ 0.75** | 24.0 % / 1.13 % (7.95 %); 70.7 / 0.85 mm² | 22.3 % / 1.28 % | 22.2 % / 3.93 % | 29.2 % / 0.70 % |
| Green | **B ≥ 0.743** | 9.8 % / 0.57 % (5.42 %); 39.7 / 0.23 mm² | 7.6 % / 0.00 % | 7.3 % / 1.67 % | 16.8 % / 0.44 % |
| Green | **C ≥ 0.765** | 24.4 % / 1.21 % (10.06 %); 63.9 / 0.78 mm² | 28.7 % / 3.07 % | 21.6 % / 4.00 % | 25.8 % / 0.65 % |
| Orange | **A ≥ 0.6** | 51.3 % / 9.98 % (23.14 %) | 43.7 % / 15.90 % | 50.4 % / 15.93 % | 60.6 % / 8.38 % |
| Orange | **B ≥ 0.6** | 42.8 % / 8.72 % (24.33 %) | 36.9 % / 15.14 % | 42.3 % / 13.84 % | 49.5 % / 7.30 % |
| Orange | **C ≥ 0.665** | 47.9 % / 7.97 % (26.57 %) | 43.7 % / 15.56 % | 46.3 % / 14.49 % | 55.3 % / 6.08 % |
| Red | **A ≤ 0.28** | 16.0 % / 0.21 % (0.57 %); 231.2 / 0.45 mm² | 11.1 % / 0.00 % | 14.9 % / 0.32 % | 23.1 % / 0.16 % |
| Red | **B ≤ 0.307** | 11.9 % / 0.22 % (0.93 %); 158.7 / 0.26 mm² | 4.3 % / 0.00 % | 15.0 % / 0.03 % | 13.6 % / 0.36 % |
| Red | **C ≤ 0.27** | 14.5 % / 0.01 % (0.10 %); 165.1 / 0.01 mm² | 7.9 % / 0.00 % | 16.6 % / 0.00 % | 16.9 % / 0.01 % |

**What the wrong ink marks are** (A at 0.75): on the six ESRF items every marked blob is a real stroke (41 of 41);
the wrong pixels are its fringe — half within 0.05 mm of the labelled stroke, all but 20 pixels within 0.25 mm,
partly the hand-traced label's own edge. On Paris 4 w02 one blob of 126 holds no labelled ink (0.07 mm²).

### 5.2 How each approach's thresholds were set

- **A (2026-10-02/03, `ink-iter certain`; 3 items: Fragment 6 and the two survey renders):** among 26 ink rules and
  14 no-ink rules on the approaches' maps, swept and calibrated leaving one item out. A's probability smoothed 0.05 mm
  was the best ink rule; the neighbourhood maximum the only no-ink rule reaching 99 % on all three items.

  | Item | Green ≥ 0.75: precision / recall | Orange ≥ 0.6: precision / recall | Red ≤ 0.28 within ± 0.27 mm: NPV / coverage |
  |---|---|---|---|
  | Fragment 6 | 0.983 / 0.118 | 0.865 / 0.453 | 0.9965 / 0.214 |
  | PHerc0139 w016 survey | 0.969 / 0.220 | 0.774 / 0.505 | 1.0000 / 0.121 |
  | PHerc0814 46527 survey | 1.000 / 0.226 | 0.916 / 0.370 | 1.0000 / 0.102 |

  On the label study's other items: 0139 region 0.931 / 0.290, 0814 region 0.921 / 0.338, 1667 w029 0.961 / 0.141,
  w02 fine 0.992 / 0.471, w02 Diamond 0.998 / 0.113 (green); NPV 1.000 on the regions, 0.9997 / 0.9943 on w02. Chosen
  on the three items themselves, so mildly optimistic; red's margin is thin (0814: NPV 0.944 at 0.29 within ± 0.25 mm). A's floor is
  ~0.25 (label smoothing 0.5): ≤ 0.25 marks nothing on prize sheets.
- **C (2026-10-06, the label study):** green and orange the loosest at which C's *real* errors (wrong marks farther
  than 0.1 mm from any labelled stroke; fringe allowed) are no larger a share than A's at 0.75 / 0.6, on the six ESRF
  items and on Paris 4; red the loosest at which C is at least as pure as A on every item. Six ESRF items: C 11.53 mm²
  found, 0.46 mm² wrong (0.76 % real errors), A 11.45 / 0.41 mm² (0.80 %); Paris 4: C 51.6 / 0.33 mm² (0.24 %), A 58.4
  / 0.44 mm² (0.29 %). Held out, green came out 0.765 in four folds of five. At A's thresholds C marks more and dirtier
  (29.4 % found, 6.08 % wrong) and its red fails inside strokes on PHerc0814.
- **B (2026-10-08):** picked from the label study's stored curves without new measurement: the loosest measured
  thresholds whose pooled wrong share stays at A's production level, fringe errors accepted. With A's thresholds B's
  red marked only 1.9 % of the no ink (its probabilities seldom fall to 0.28).
- **D (2026-10-11, its evaluation's step 6):** C's rule (0.1 mm fringe) on the sentinel's scored pixels, against A on
  the same pixels: green 0.75 (A's own), orange 0.615, red 0.26; leaving one scroll out moves them by ≤ 0.035.
  - **Green:** on the two survey renders it finds 11.8 % of the ink with no wrong mark (A 22.5 %, 1.55 %); on Paris 4
    w02, 39.1 % against 35.1 % at the same purity.
  - **Red:** it stops at 0.26 because on the 1667 region D marks labelled ink as no ink above it, where A marks none.
    It finds 6.8 % of the no ink (item mean; A 16.9 %).

- **E (2026-10-12):** A's rule structure on the mean of A–D at round thresholds 0.70 / 0.60 / 0.30, the rounding of the leave-one-scroll-out choices (green 0.66–0.72, orange 0.55–0.60, red 0.30–0.33, each the loosest at A's purity on the other scrolls; `ensemble_labels`). On all 8 items, against A at its own thresholds: green 98.1 % correct, 40.6 % of the ink (A 98.5 %, 30.8 %); the orange band 81.9 %, 19.7 % (A 81.8 %, 31.2 %); red 99.86 %, 31.6 % of the no ink (A 99.67 %, 23.6 %). Per scroll it holds A's purity except PHerc1667's green (87.4 vs 91.2 %; 0.09 mm² more wrong, 0.02 mm² of it beyond 0.1 mm).

### 5.3 The held-out ranking (`proper_rank`, 73 approaches of 11 stored models × 4 readings, 2026-10-05)

Rule and threshold chosen leaving one scroll out (Fragment 6, PHerc0139, PHerc0814, PHerc1667); scored by the net
benefit at a purity level (ink 98 %, no ink 99.6 %).

| | Ink, 98 % | No ink, 99.6 % |
|---|---|---|
| Rank 1 | A + B averaged, plain + ×0.7 + 180°, smoothed ≥ 0.740: 11.8 % found, 0.44 % wrong, held on every item | B read plain, ≤ 0.317: 14.8 % found, 0.34 % wrong, held on every item |
| Held on every held-out item | 3 of 73, each an average of A and one 128-px model | 2 of 73, both single 128-px models |
| **Production (A) as it runs** | 22.2 % found, 3.44 % wrong (worst item 7.95 %) | **13.6 % found, 0.31 % wrong, held on every item; the highest score** |
| A recalibrated | rank 48: ≥ 0.812, 4.7 % found, 3.75 % wrong | rank 30 |
| C recalibrated | rank 68 of 77 | rank 72 of 77 (fails PHerc0814) |
| B (plain + 180°) recalibrated | rank 36: ≥ 0.773, 6.8 % found, 2.19 % wrong | rank 20: ≤ 0.307, 11.2 % found, 0.10 % wrong |

- **Like-for-like:** made to find what production finds (22.2 %), no approach is purer than production on the six
  items (production 3.44 % wrong; rank 1 3.92 %). The curves cross: averages are cleaner where few marks are made.
- **No average of three or four models held** (0 of 14). PHerc0814 decides the no-ink side: with it left out, 62 of
  73 approaches mark ink as no ink there.
- **Decision:** A's labels unchanged.

## 6. Other findings that shape the pipeline

| Topic | Finding | Consequence |
|---|---|---|
| Render input | The archive's extracted sheet holds only the sheet's own voxels; most of what the models read around the surface is scan data outside it. The official render reads the same ±75 µm window. | Every sheet is rendered from the scan along the mesh (33 layers), nothing masked |
| Depth window | A on the labelled items: shifting the 17-layer window ±4–6 layers is clearly worse; ±1–2 layers or nearby-window averages change AUC/AP by < 0.5 point, mixed on the survey renders | The standard window, centred on the mesh |
| Depth search (2026-10-12) | All four approaches read the 8 items with the surface moved −118 … +118 µm (17 depths) and through the push / pull viewer's auto-depth rule. Depth 0 is the best depth or within noise of it (only A gains +0.031 ± 0.019 at +30 µm). The rule at the very-likely threshold over ±118 µm loses 0.18–0.22 of ink found at FPR 0.5 %, takes the decoy cut's true FDR from 3–8 % to 12–29 % and makes ~25 % of green marks wrong. Tuned leaving one scroll out (±15–30 µm), it never beats depth 0; its chosen depths re-rendered as a surface lose 0.15–0.28 | Meshes stay as traced; auto depth is a visual aid within ±2–4 presses, never a label source (`../ink_detection/ink9um_train/experiments/depth_search/README.md`) |
| Mesh placement (2026-10-08) | The main extraction's pieces fire on the depth-reversed reading ~10× more than the first extraction's sheets, yet every mesh and render property measured equal (orientation, normals, grid, the papyrus face's depth from the mesh, roughness, separation from neighbouring windings). Moving the render per pixel onto the papyrus face or the sharpest-fibre layer (`snap_*` experiments) never beat the render as made | Sheets are rendered as traced; a sheet is judged by its decoy |
| Fine-tuning on few labels (2026-10-08 … 11) | Iterations 1–2 on automatic A + C labels (PHerc0211, 0211_main, 0800_main, 0813, 0175A_main), 3–8 on PHerc0800_main with strokes chosen by an agent: the green grows on held-out sheets, but on main-extraction pieces the reversed reading grows with it (decoy ratio ≥ 1). Unlabelled first-extraction sheets take the gain with no decoy rise | An iteration is judged by the decoy ratio and blind reading, not by green area |
| Whole-mesh push / pull (2026-10-12, `pushpull_A`) | site3_grown moved with VC3D's push / pull (7.4 µm per press): A's green holds within ±2 presses (9.2–9.8 mm²) and falls beyond (8 presses 6.5, 16 presses 0.3 mm²) | Agrees with the depth search: the mesh as traced |
| Mesh holes | Hole shapes placed on the labelled items: ink found at FPR 0.5 % −18 % (median), green recall −26 %, AUC −1.8 points, within ~0.3 mm of a hole | Holes cost ink near them; the main extraction interpolates its pieces over enclosed holes |
| Views | On official 128-px models the 4-pass reading raised ink found at FPR 0.5 % from 19.5 to 26.7 %, gaining on every clean object; for the all1 models two views capture most of the gain | Two views per approach |
| Ensembles | No average of 3–4 models held its label purity on every held-out scroll (0 of 14); for detection the 2-model ensemble is within noise of A at 3× the cost | Single models |
| Ensembles of A–D for labels (2026-10-12, `ensemble_labels`) | Leaving one scroll out, thresholds at A's purity on the training scrolls: the plain mean of A, B, C, D with A's rule structure covers 45 % of the ink with green against A's 30 % (real errors beyond 0.1 mm 0.6 vs 0.5 % of marks) and 32 % of the no-ink with red at 99.78 % (A 22 %, 99.62 %); detection +0.041 ± 0.018. Less pure on the PHerc0139 and PHerc1667 regions (green 85–89 % vs 91–95 %) and red 95.8 % on PHerc0814. A learned linear combiner matches the mean; a learned conv net fits its training scrolls and fails held out | Approach E (the mean at 0.70 / 0.60 / 0.30) joins iteration 0 (2026-10-12); the automatic labels stay A's |
| Fine-tuning A on E's labels, unseen object (2026-10-12, `finetune_on_e`) | Fragment 6 (no model trained on it; A's green covers 12 % of its ink): A fine-tuned 400 steps on E's automatic labels (green + orange as ink, 5.6 mm², 90 % correct) from 192 mm² of it, read on a held-out 140 mm² part. At equal purity it is worse: green covers 19 % of the ink at 90 % correct (A 36 %), none at 95 %; red 16 % at 99.5 % (A 26 %); ink found −0.088 ± 0.057. At A's thresholds its green grows 4.7× (covers 46.5 %) but is 85 % correct (A 97.5 %); the reversed reading rises with it | A fine-tune on automatic labels shifts A's probability scale up rather than separating ink better; labels from it at A's thresholds would carry its errors. The iterations stay judged on the held-out sheet's decoy and blind reading |
| Line gaps | On the ink image of the unrolled scroll (scrollprize.org banner): line pitch 5.66 mm, letter band 2.18 mm; the middle third of the gap holds 4.5–5.8 % ink against 32–35 % in the line | Red between rows is mostly right; some ascenders / descenders reach in |
| Fine-tune recipe | The from-scratch recipe (SGD 1e-3, batch 64, no EMA) on a few marks turned most of a held-out sheet into ink; ink-only labels did the same; automatic no ink at 3 × the ink kept the maps in check | Recipe v2: SGD 1e-4, batch 16, EMA 0.99, ink ≤ 25 % of the supervision, automatic no ink by default, drawn pixels weigh 4 |
| EMA start | The official trainer's weight average began at the random initialisation when loading a weights-only checkpoint (5 % left after 300 steps) | Fixed to start from the checkpoint (`ink9um_job.start_from_checkpoint`) |
| Labels from the model | Ink labels taken from the model's own maps raise the depth-reversed reading along with the forward one (a decoy failure) | Ink labels come from strokes read by a person; automatic ink only on request; judge an iteration on the held-out sheet against the depth-reversed reading |
| DinoVol | On the survey renders 2.5 % of the ink found at FPR 0.5 % (PHerc0139) though trained on their fine labels | Removed from the pipeline |
| Official `ink_9um` seeds | Alone or averaged, under 0.1 % of the ink at 98 % precision on the six items | Removed |

The rows on unread scrolls' sheets (mesh placement, fine-tuning on few labels, whole-mesh push / pull) were measured on
renders whose normals were still oriented cell by cell toward a scroll axis; where that flipped part of a sheet, its
depth-reversed reading mixed the two orders. Renders now take one orientation per sheet (`METHOD.md`).

## 7. Limits

- **A small test set:** 8 items, ~9 cm²; four scrolls for the label study (five for the all1 models). The SEs come
  from 4–8 values and a block bootstrap.
- **Selection optimism:** every pipeline and threshold was chosen on these items.
- **Format:** the prize format is two small survey renders at 9.362 µm (31 mm², 9.3 mm² of ink). Nothing is measured
  at 8.64 µm.
- **Density:** the items are text-dense; on prize sheets with little ink the automatic labels will be less pure.
- **Iterations:** the thresholds were measured on the stored models. A fine-tuned A's calibration was measured once
  (`finetune_on_e`, Fragment 6): it moved up, and A's thresholds then marked 4.7× the green at 85 % correct. On scrolls
  the held-out sheet's share above 0.5 is the drift check.
- **Labels:** hand-traced; they miss faint ink (NPVs are upper bounds) and their edges cap pixel precision at ~97–98 %.

## 8. Sources

| What | Where |
|---|---|
| A, B training and the 276 pipelines | `../ink_detection/ink9um_train/README.md` ("Production model"), `experiments/all1_refit/README.md` and `results/` (sentinel, readings, pipelines) |
| C: pretraining, fine-tune, sentinel | `../ink_detection/ink256_pretraining/docs/RESULTS.md`, `README.md` |
| D: training, sentinel, pipeline pick, label thresholds | `../ink_detection/ink9um_train/experiments/all1_r3d50/README.md` (reports in the model folder) |
| Depth search (17 depths, the auto-depth rule, realized surfaces) | `../ink_detection/ink9um_train/experiments/depth_search/` (README.md, SOURCES.md, `results/`) |
| Ensembles of A–D for the automatic labels | `../ink_detection/ink9um_train/experiments/ensemble_labels/` (README.md, `results/ensemble.md`) |
| A fine-tuned on E's automatic labels (Fragment 6) | `../ink_detection/ink9um_train/experiments/finetune_on_e/` (README.md, `results/`) |
| Model cards | the release's `models/<model>/MODEL_CARD.md` |
| The rule study, the label study, the line-gap study and the experiments | their code and per-item records were not kept (2026-10-08); the numbers above are what they measured |
