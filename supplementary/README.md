# Supplementary figures and records

Every figure is made from the models' stored maps, with one rule per style, fixed before any figure:

- **Ink map** (`*_raw.png`): each model's reading (the mean of its views' probabilities) white on black, stretched from
  its median to its 99.5th percentile over the sheet's valid pixels.
- **Scored** (`*_scored.png`): each model at the threshold that marks 0.5 % of the labelled no-ink pixels as ink (the
  metric's own threshold): white = ink found, blue = ink missed, orange = false ink, over the dimmed CT.
- **Windows** are chosen from the labels (the most labelled ink), never from a prediction; a sheet without labels is
  shown whole.

## Figures (`figures/`)

| Figure | Shows |
|---|---|
| [`items_frag6_scored.png`](figures/items_frag6_scored.png), [`items_frag6_raw.png`](figures/items_frag6_raw.png) | Fragment 6 (held out from every model): CT, labels, A, B, C, D, D1, E |
| [`items_w02fine_scored.png`](figures/items_w02fine_scored.png), [`items_w02fine_raw.png`](figures/items_w02fine_raw.png) | Paris 4 w02, fine scan pooled (the item with the most labels): the same |
| [`detection_items.png`](figures/detection_items.png) | ink found at FPR 0.5 % on the 8 held-out items: each reading's mean ± its paired bootstrap SE, the items as dots |
| [`pherc0211_iterations.png`](figures/pherc0211_iterations.png) | PHerc0211's held-out sheet QX58, whole: E, D1, D, A, B at iteration 0 and iteration 1, each beside its depth-reversed reading (the control) |

The numbers in each panel are the whole item's ([`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md) §2).

## Records (`records/`)

| Path | What |
|---|---|
| [`records/pherc1447/`](records/pherc1447/README.md) | PHerc1447 w058 / w060: the scores of A–E and D1 (SUPPLEMENTARY.md §2) |
| `records/official_ink_9um/` | the official model's evaluation by `ink9um evaluate` (Fragment 6 and the official validation regions, step 75k of both seeds, beside the first retrain r1), cited by the comparison and by `code/ink_detection/ink9um_train/` |

## The comparison (`comparison/`)

The official 9 µm model and Reader V3 beside this repository's models, and the First Letters sheets: [`comparison/`](comparison/README.md).
