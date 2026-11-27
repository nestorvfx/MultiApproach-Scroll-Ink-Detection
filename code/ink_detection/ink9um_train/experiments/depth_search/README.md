# depth_search: A, B, C and D across the depth of the surface (2026-10-12)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

**Question.** If each pixel may be read a little above or below the mesh, which approach finds more ink? Does the push /
pull viewer's "auto depth" rule help, or does it only inflate the score? Asked on the eight labelled
sentinel items (`../../../../ink_detection_iteration/docs/METRICS.md` §1). The shifts are the same in µm on every item;
the rule's threshold is swept, chosen leaving one scroll out and also reported at each approach's own "very likely"
threshold; the realized test is included, raw and smoothed.

## Process

1. **Thick renders.** Each item is rendered again from its public scan and mesh with about ±230 µm of depth, in the
   item's own format and with its own preparation (`SOURCES.md`: sources and checks against the official renders).
2. **17 depths.** The surface is moved −118.4 … +118.4 µm along its normal in 14.8 µm steps: the viewer's ±16 presses,
   2 apart. Positive is toward the scroll axis, the way VC3D's A pushes. Each depth is written as an item-format render.
   "Official" = the sentinel's own render, unchanged.
   - Each depth reads the nearest plane of a finely spaced thick volume (≤ 1.6 µm from its shift), never an
     interpolation between planes, which would blur every depth but 0.
   - Data more than 330 px from every inferred pixel is zeroed. No inference window reads it, so the maps are
     unchanged and the files much smaller.
3. **Inference.** Each approach reads every render with its production model and views (table), forward and
   depth-reversed (`ink_iter/ink9um_infer.py`, the official recipe's passes).
4. **Readings** (table below) are built per pixel from the 17 maps, and scored on the same pixels with the same
   bootstrap draws. Every difference is therefore paired, between approaches too.
   - The pixels: the sentinel's scored pixels within each part's render box (the scored area + 256 px), where our
     render has papyrus at every depth.
   - S3 has only masked scans. A pixel is left out where the mask zeroes a plane that the official render (made from
     the unmasked scan) has; per part in `results/records/depths_*.json`. Most affected is the PHerc0814 survey item,
     at 3.7 % of its papyrus.
5. **Realized test.** The rule's chosen depths become a real surface. The thick volume is re-sampled along it and read
   again.

| Approach | Model | Views | Own thresholds: green / orange / red |
|---|---|---|---|
| A | `ink9um_all1-w256/A_ckpt_035000.pth` | plain, 180° | 0.75 / 0.6 / 0.28 |
| B | `ink9um_all1-p128/ckpt_035000.pth` | plain, 180° | 0.743 / 0.6 / 0.307 |
| C | `ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth` | 180°, vertical flip | 0.765 / 0.665 / 0.27 |
| D | `ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth` | plain, depth ×1.25 / in-plane ×0.8, 180° | 0.75 / 0.615 / 0.26 |

## Readings

An approach's **probability** is the mean of its forward views, the map its label rules read. Its **decoy** is the same
reading built from the depth-reversed views. All readings were fixed before any score.

| Reading | What it is |
|---|---|
| depth *s* | the probability with the surface moved *s* µm (the **depth profile**; depth 0 is the baseline) |
| official | the same on the sentinel's own render: shows what our re-render changes |
| pipeline depth 0 / official | the production reading (the mean of the views' ranks), for reference |
| rule *t* *R* | the viewer's auto depth over the depths within ±*R* steps; see below |
| mean *R* / max *R* | the probability's mean / maximum over the depths within ±*R* steps |
| … (LOSO) | rule *t* and *R*, or mean / max *R*, chosen leaving one scroll out: the best mean over the other scrolls' items |
| real raw / real smooth | the rule's depth per pixel (own orange *t*, ±118 µm) made a surface, as chosen and smoothed (Gaussian 0.1 mm), re-sampled and read again |

**How the rule works:**
- It smooths the probability at stroke scale (Gaussian 0.05 mm, the green rule's).
- Where the smoothed value reaches *t* at some depth, the reading takes the probability at the depth of the highest.
  Elsewhere it takes the depth of the lowest.
- Ties go to the depth nearest the surface.
- *t* is swept over 0.30–0.90 plus the approach's green and orange; *R* over 1, 2, 4, 6 and 8 steps.

The decoy goes through the same rule on the reversed maps. In the realized test, the reversed rule's surface is read
reversed.

**Why the decoy and the realized test matter.** The rule picks each pixel's best-looking depth. That raises ink and
lowers papyrus by construction, even where the extra signal is noise. Two checks separate real gains from that:
- the decoy goes through the same selection, so its score shows how much selection alone inflates;
- the realized surface has to be a real, readable sheet, not a mosaic of per-pixel choices.

## Metrics (what each number means)

| Metric | Meaning |
|---|---|
| **Ink found at FPR 0.5 %** | Per item, the threshold that marks 0.5 % of the labelled no-ink papyrus; the share of the labelled ink above it. The mean over the 8 items. Higher = more ink separated from papyrus at the same false alarms. Computed on the pooled ranks of the reading and its decoy, as the sentinel does. |
| ± SE | 1 mm-block bootstrap (500 draws) of the 8-item mean |
| vs depth 0 (paired SE) | this reading minus the same approach at depth 0, with the SE of that difference over the same draws |
| AUC / AP | item means over the scored pixels |
| False ink by strokes | the share of no-ink pixels 0.1–0.5 mm from labelled ink marked at the FPR-0.5 % threshold. Lower = crisper strokes. |
| Decoy true FDR @ 1 % | The label-free cut: the threshold where marked decoy pixels are 1 % of marked reading pixels. The true share of no-ink among the reading's marks there, as an item mean. Near 1 % = the cut stays honest; higher = selection inflated the reading more than its decoy. |
| Labels: correct / wrong | The approach's own rules on the reading: green (smoothed ≥ green), the orange band (between orange and green) and red (the maximum within ±0.27 mm ≤ red). Of the pixels a label marks, the share right and wrong (100 %). Wrong ink marks split by distance to labelled ink: the stroke's fringe (≤ 0.1 mm, partly the hand-traced label's own edge) and beyond (> 0.5 mm = ink where no stroke is near). |
| Labels: covers | the share of all labelled ink (red: of all labelled no-ink) a label marks correctly |

**The check of our renders.** The official reading is scored on the same pixels beside our depth 0, and on the
sentinel's own items, where the production reading must give the stored numbers again (METRICS.md §2).

## Results

**The checks hold.** Each approach's reading of the sentinel's own renders reproduces its stored sentinel number
exactly: A 0.323, B 0.282, C 0.363, D 0.380. Our re-rendered depth 0 scores the same as the official render, within
±0.008 (paired SE 0.005–0.008).

Ink found at FPR 0.5 % (mean of 8 items), and each reading's difference to the same approach's depth 0 ± paired SE:

| Reading | A | B | C | D |
|---|---|---|---|---|
| **depth 0** (the mesh as traced) | **0.323** | **0.290** | **0.354** | **0.371** |
| best single depth | +29.6 µm: +0.031 ± 0.019 | +29.6 µm: +0.006 ± 0.016 | +29.6 µm: +0.003 ± 0.014 | 0 µm (−14.8: −0.003) |
| official render − ours | −0.002 | −0.006 | +0.007 | +0.008 |
| viewer rule, own orange, ±118 µm | **−0.222** ± 0.021 | −0.177 ± 0.017 | −0.202 ± 0.020 | −0.194 ± 0.018 |
| viewer rule, chosen leaving one scroll out | −0.006 ± 0.012 | −0.013 ± 0.010 | −0.018 ± 0.008 | −0.053 ± 0.011 |
| mean over depths (LOSO) | −0.003 ± 0.012 | +0.010 ± 0.009 | −0.012 ± 0.010 | −0.001 ± 0.005 |
| max over depths (LOSO) | −0.023 ± 0.012 | −0.005 ± 0.010 | −0.018 ± 0.008 | −0.051 ± 0.011 |
| realized surface, raw / smoothed | −0.226 / −0.198 | −0.228 / −0.148 | −0.275 / −0.259 | −0.278 / −0.227 |

Leave one scroll out always picks a narrow range (±1–2 steps = ±15–30 µm = ±2–4 presses) and mostly a high t
(0.7–0.85; D's choices vary, 0.3–0.7). The decoy cut's true FDR at nominal 1 % is 3–8 % at depth 0, 12–29 % under the
rule at ±118 µm and 13–48 % on the realized surfaces.

(The depth-profile figure: `python plot_profile.py results/depth_score.json results/depth_profile.png`.)

**Approach A's automatic labels, all 8 items** (`results/A_auto_depth_detail.md` has every item; made by
`label_detail.py` and `format_detail.py`). Auto depth at A's orange threshold, searching ±2 … ±16 presses:

| Reading | Green: correct / wrong | Green wrong: fringe / beyond (>0.5 mm) | Green covers | Orange band: correct / wrong | Orange covers | Red: correct / wrong | Red covers |
|---|---|---|---|---|---|---|---|
| **depth 0** | **98.5 / 1.5 %** | 1.0 / 0.6 (0.3) | 30.8 % of the ink | **81.8 / 18.2 %** | 31.2 % | **99.67 / 0.33 %** | 23.6 % of the no-ink |
| auto ±2 presses | 97.3 / 2.7 % | 1.3 / 1.4 (0.9) | 34.2 % | 80.9 / 19.1 % | 29.7 % | 99.54 / 0.46 % | 30.6 % |
| auto ±4 presses | 96.6 / 3.4 % | 1.6 / 1.8 (1.2) | 36.5 % | 77.4 / 22.6 % | 29.1 % | 99.39 / 0.61 % | 34.3 % |
| auto ±8 presses | 90.5 / 9.5 % | 2.2 / 7.3 (5.4) | 39.4 % | 66.3 / 33.7 % | 27.6 % | 99.06 / 0.94 % | 38.3 % |
| auto ±16 presses (viewer default) | 73.2 / 26.8 % | 3.6 / 23.3 (15.4) | 41.7 % | 48.7 / 51.3 % | 26.6 % | 97.16 / 2.84 % | 39.5 % |
| auto, chosen leaving one scroll out | 99.2 / 0.8 % | 0.6 / 0.2 (0.0) | 22.5 % | 89.7 / 10.3 % | 28.1 % | 99.47 / 0.53 % | 33.5 % |

B, C and D behave alike at depth 0 and under the rule (`results/depth_score.md`: every reading, item and label).

**Conclusions:**
1. **The meshes sit at the right depth.** For every approach, depth 0 is the best single depth or within noise of it.
   Only A gains a little 15–30 µm toward the scroll axis (+0.031 ± 0.019, under 2 SE). Each approach loses ink within
   ±45 µm, and almost all of it by ±90 µm.
2. **The viewer's auto-depth rule, as set by default** (A's very-likely threshold over ±16 presses), loses 0.18–0.22
   of ink found, breaks the label-free cut, and makes a quarter of A's green and half of its orange wrong, mostly far
   from any stroke: taking each pixel's most ink-like of 17 readings selects noise, and the decoy gains as much.
3. **Within ±2–4 presses it is usable for labels:** a little more of every label (green covers 34–37 % of the ink
   against 31 %, red 31–34 % of the no-ink against 24 %) at a small purity cost (green 96.6–97.3 % correct against
   98.5 %).
4. **Tuned on held-out scrolls, the rule never beats depth 0 in detection** (−0.006 to −0.053); the mean over ±15–30 µm
   ties depth 0.
5. **The realized test confirms it.** Turned into a real surface and read again, the rule's chosen depths lose
   0.15–0.28: the per-pixel combination is not a preview of a better surface. This agrees with METRICS.md §6 "Mesh
   placement".

## Reproduce

**Data** (the study's stored archives: `thick`, `data`, `maps`, `meta`): unpack every
`*.tar.zst` into `/workspace/de/` (`zstd -dc <archive> | tar -xf - -C /workspace/de`). That restores the thick volumes
(`thick/`), the item data (`data/`), every map (`maps/`: all views at depth 0 and on the official render, the view
means elsewhere, the realized surfaces'), the realized depths (`realized/`), each depth's `render.json` / `valid.png`
(`depths/`), the records and results. The depth and realized volumes themselves are not stored: they are re-made exactly
from the thick volumes.

**Environment:** this folder's `scripts/setup.sh` (ink9um_train, A–D from HF) and `../../../../ink_detection_iteration`'s
`.venv-official` (the inference engine). Variables: `INK9UM_DATA=/workspace/de/data INK9UM_RUNS=/workspace/de/runs
INK9UM_LAYOUT=all1`.

**Steps** (`python -m ink9um_train.depth_search <step>`; times on an RTX 3090):

| Step | Does | Time |
|---|---|---|
| `items` | the 8 items' parts (and the render folders the sentinel reads) | 1 min |
| `probe --kind aligned`, `probe_frag` | the official renderer's conventions (`results/records/probe_*.json`) | minutes |
| `thick --kinds aligned,coarse,dls,frag` | the thick volumes from the public scans (40 GB of chunks fetched) | ~1.5 h |
| `full --items <ids>` | per item: its 17 depth renders and the official render, read by A–D, maps compacted | ~2.3 h for all |
| `realize` | the realized surfaces, rendered and read | ~1 h |
| `score` | every reading scored → `results/depth_score.{md,json}` | ~1.7 h |

Then `python label_detail.py A results/label_detail_A.json`, `python format_detail.py results/label_detail_A.json
results/A_auto_depth_detail.md` and `python plot_profile.py results/depth_score.json results/depth_profile.png` (this
folder).
