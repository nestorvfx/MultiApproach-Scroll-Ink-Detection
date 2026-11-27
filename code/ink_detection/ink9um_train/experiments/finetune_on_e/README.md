# finetune_on_e: A fine-tuned on approach E's automatic labels, on an unseen weak object (2026-10-12)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Answer.** No improvement. The test object was Fragment 6, which no model has seen and where A's green finds the
least ink. A fine-tuned for 400 steps on E's automatic labels from part of it then read the held-out part worse at
equal purity:
- green covers 19 % of the ink at 90 % correct, against A's 36 %, and none at 95 %;
- red covers 16 % of the no ink at 99.5 % correct, against 26 %;
- ink found −0.088 ± 0.057 (1.5 SE).

It does mark much more as ink at A's fixed thresholds: green covers 46 % of the ink instead of 12 %. But that green is
85 % correct instead of 97.5 %, and its orange 42 % instead of 83 %. The fine-tune raised the probability scale, not
the separation of ink from papyrus. The next iteration's automatic labels would carry those errors.

**Question**. On an evaluation object where the models show little ink, like a prize scroll at first, does
fine-tuning A for 400 steps on approach E's automatic labels from one part of it improve the reading of its held-out
part? Measured as ink found, green / orange / red correct and wrong, against iteration 0 (A as stored).

## Process

1. **Object: Fragment 6** (PHerc0051, the sentinel's `test_frag6`, its official render, 9.6 µm).
   - It is the only labelled object no model has trained on.
   - A's green covers 12 % of its ink, the least of the 8 sentinel items (Paris 4 w02: 47 %).
   - The weaker 0139, 0814 and 1667 regions are unseen too, but A–D trained on the rest of their segments with
     human labels: not like a prize scroll.
2. **Split** (`split.py`):
   - held out: rows 0:1500, 140 mm² with 16.0 mm² of ink; its labels are used only for scoring;
   - gap: every pixel within 300 px (2.9 mm) of it, more than a 256-px window, so no window around a training label
     reaches it; held-out part and gap are blanked in the training input;
   - training area: the rest, 192 mm². Its own human labels (16.6 mm² of ink) are never trained on; they only measure
     the automatic labels.
3. **Automatic labels on the training area** (`run.py labels`), as the pipeline makes them for the author's iterations
   (green + orange as ink):
   - E = the mean of A–D's probabilities on the render;
   - ink = E smoothed 0.05 mm ≥ 0.60;
   - no ink = E ≤ 0.30 everywhere within ±0.27 mm, in 1-mm discs up to 3× the ink (no loosening was needed);
   - both only where the whole ±0.27 mm square is training area;
   - compiled by `ink_iter.labels.compile_labels`, with the ink share capped at 25 % by `ink9um_finetune.cap_ink_share`.
4. **Fine-tune** (`run.py train`): `ink_iter/ink9um_job.py`, the official trainer, from A (`A_ckpt_035000.pth`) with
   the config's recipe: SGD 1e-4, warm-up 30, batch 16, EMA 0.99, `spatial_only`, 400 steps, seed 42.
5. **Read** (`run.py infer`): the fine-tuned A on the whole render, A's views (plain + 180°), forward and
   depth-reversed. Then **score**, **matched** and **figure** on the held-out part.

Time on the RTX 3090:

| labels | fine-tune (segment build + 400 steps) | read | score + matched + figure |
|---|---|---|---|
| 4 s | 217 s | 20 s | ~70 s |

## Metrics (held-out part's labelled pixels)

| Metric | Meaning |
|---|---|
| ink found at FPR 0.5 % | the share of labelled ink above the score at which 0.5 % of the labelled no ink is passed; ± the 1 mm block bootstrap SE (500 draws), paired on the same draws for the difference |
| AUC / AP | ranking of ink over no ink, over all thresholds |
| green / orange band / red | the label rules on the reading: green = smoothed 0.05 mm ≥ 0.75, orange band 0.60–0.75, red = maximum within ±0.27 mm ≤ 0.28 (A's production thresholds; E at its own 0.70 / 0.60 / 0.30) |
| marked; correct; covers | the labelled area a rule marks (mm²); the share of it that is right; the share of all labelled ink (red: no ink) it marks right |
| wrong beyond fringe | wrong ink marks more than 0.1 mm from labelled ink (not just a stroke's edge) |
| covers at X % correct | the same rule at the reading's own threshold that makes it X % correct (the loosest): equal terms when a fine-tune moves the probability scale |
| decoy cut 1 % | the label-free cut (the depth-reversed reading as decoy, nominal FDR 1 %): ink it finds and its true FDR |

## Results (`results/`: split.json, labels.json, score.json, matched.json, figures)

**The automatic labels** (training area, against its own human labels):

| | marked | correct | covers |
|---|---|---|---|
| ink | 5.56 mm² (3.0 green) | 89.9 % | 30 % of the area's ink |
| no ink | 17.04 mm² | 99.2 % | 10 % of its no ink |

The ink is 24.6 % of the supervision (nothing capped), in 192 windows: 400 × 16 steps use each window about 33 times.

**The held-out part** (140 mm², 16.0 mm² of ink):

| | A as stored (iteration 0) | **A fine-tuned on E's labels** | E (reference) |
|---|---|---|---|
| Ink found at FPR 0.5 % | 0.342 ± 0.049 | 0.254 ± 0.079 (−0.088 ± 0.057) | 0.314 ± 0.051 |
| AUC / AP | 0.918 / 0.722 | 0.922 / 0.685 | 0.943 / 0.749 |
| Green at A's thresholds: marked; correct; covers | 1.88 mm²; 97.5 %; 11.5 % | 8.79 mm²; 84.6 %; 46.5 % | 3.09 mm²; 94.5 %; 18.3 % |
| Green wrong (beyond the fringe) | 0.05 mm² (0.003) | 1.35 mm² (0.62) | 0.17 mm² (0.002) |
| Orange band: marked; correct; covers | 6.97 mm²; 82.6 %; 36.0 % | 8.88 mm²; 42.0 %; 23.4 % | 5.10 mm²; 80.9 %; 25.8 % |
| Orange wrong (beyond the fringe) | 1.21 mm² (0.48) | 5.15 mm² (3.51) | 0.97 mm² (0.46) |
| Red: marked; correct; covers | 26.2 mm²; 99.5 %; 21.1 % | 36.1 mm²; 99.3 %; 28.9 % | 40.8 mm²; 100.0 %; 32.9 % |
| **Green covers at 97.5 / 95 / 90 % correct** | 11.2 / 18.2 / 36.3 % | **0 / 0 / 19.4 %** | 12.1 / 16.9 / 31.4 % |
| **Red covers at 99.9 / 99.5 % correct** | 8.2 / 25.9 % | **9.5 / 15.6 %** | 36.6 / 57.5 % |
| Decoy cut 1 %: finds; true FDR | 1.8 %; 8.2 % | 0.01 %; 98 % | 49.8 %; 17.1 % |

`results/held_out_compare.png` shows CT surface | labelled ink | A as stored | A fine-tuned | E on the held-out part
(probability 0–1 as black–white). The fine-tuned A reads the same letters brighter, and the papyrus around them
brighter too. `results/training_labels.png` shows the training labels (green ink, red no ink, blue blanked).

## Conclusions

- **The fine-tune did not make A read the unseen part better.** At equal purity it covers less ink and less no ink.
  Its most confident pixels are never 95 % correct, and its ranking is no better (AUC 0.922 vs 0.918, AP lower, ink
  found −0.088 ± 0.057).
- **It shifted A's probability scale up.** At A's fixed thresholds green grows 4.7× (covers 46.5 % of the ink) at 85 %
  correct, and the orange band turns 58 % wrong. The depth-reversed reading rises with the forward one: the label-free
  cut finds nothing at 98 % true FDR.
- **For the iterations:** labels made from such a fine-tune at A's thresholds would teach the next iteration about
  1.4 mm² of wrong green and 5 mm² of wrong orange per 140 mm². This is the confirmation bias that self-training
  methods guard against.
- **E is the better label source here as it stands.** Its red covers 57.5 % of the no ink at 99.5 % correct (A 25.9 %),
  and its green is on par with A's at equal purity.
- **Limits:** one object, one seed, one schedule (400 steps on 192 windows). Not tested: fewer steps, soft
  (probability) targets from E, a teacher updated during training. Those are the standard remedies for confirmation
  bias in self-training (CBST, Zou et al. 2018; DAFormer, Hoyer et al. 2022; the source-free survey of Fang et al.
  2024).

## Reproduce

To re-make it: a GPU box with depth_search's data (`../depth_search/README.md`, "Reproduce": the item renders and A–D's
maps of them) and ink_detection_iteration with `.venv-official`. Run `bash run_box.sh` (detached), about 5 minutes.
Output goes to `/workspace/de/finetune_e/test_frag6/`: split, labels, `ft/` (the fine-tune and its checkpoint),
`maps/A_ft.npz`, the results.
