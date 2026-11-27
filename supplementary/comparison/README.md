# The comparison: the official 9 µm model, Reader V3 and the First Letters sheets

Everything in the release that measures or shows models other than this repository's: this folder, the section "Comparison" of
[`../../README.md`](../../README.md) and the section "Comparison" of [`../../SUPPLEMENTARY.md`](../../SUPPLEMENTARY.md).
Removing the three leaves the release complete.

## How it was made

One engine for every model, the release's `code/ink_detection_iteration/src/ink_iter/ink9um_infer.py` (the official
inference recipe), forward unless noted; maps float16 per view; T4 GPUs.

| Model | Checkpoint | Reading |
|---|---|---|
| A, B, C, D, D1 | as released (`../../models/`), sha256 checked | their production views (`../../SUPPLEMENTARY.md` §2); E = the mean of A–D |
| official `ink_9um` | [`scrollprize/ink_9um`](https://huggingface.co/scrollprize/ink_9um) @ `7109667e`, `hybrid_3d2d-seed43/step-0{1,2,3}0000.pth`, uniformly averaged | the 4-pass (plain, in-plane ×0.7, depth ×1.25 / in-plane ×0.8, 180°): the mean of the views' ranks |
| Reader V3 | [`domenicor046/reader-v3`](https://huggingface.co/domenicor046/reader-v3) @ `aee1d64b`, `reader-v3.pth` (sha256 `ea405417…`, the same file as at `39f626e5`) | plain, 384-px windows |

| Target | Renders | Directions |
|---|---|---|
| the 8 held-out items | the sentinel's renders (each part's own, as `tta20` scored them) | forward |
| PHerc1447 w058, w060 | the dataset's 24-layer renders, cut to the labelled area + 384 px, layers reversed (a probe chose the order before any score: Reader V3 on w058, AUC 0.475 as stored, 0.851 reversed) | forward |
| PHerc0211 QX58, site1s2 | the renders of `../../pherc0211/` (`ink-iter render` from the open CT, one normal orientation per sheet; 3848 × 3280, 2474 × 2120 px) | QX58 forward and depth-reversed |
| the First Letters sheets | each mesh as supplied with its submission, rendered from the open CT by the pipeline (`custom_sample.py`, `render`) with one normal orientation per sheet | forward (Reader V3 also reversed: a check of the depth order) |

**Renders of the First Letters sheets.** No axis is published for these scrolls; the volume's centre stands in for
it. The pipeline's render takes one normal orientation for the whole sheet (the side most of its cells face toward the
axis), so the rough axis only picks the recto; `records/fl_renders.json` gives the share of cells facing it and Reader
V3's forward and reversed readings (the forward is the stronger on every sheet). PHerc0306B's mesh is shown in reading
orientation (its rows flipped, as its claim image is the render flipped top to bottom); PHerc0343's maps are shown
turned 180°, the submission's reading orientation.

## Figures (`figures/`)

Styles as in [`../README.md`](../README.md): ink maps white on black (each stretched from its median to its 99.5th
percentile), and scored panels (white = ink found, blue = ink missed, orange = false ink).

| Figure | Shows |
|---|---|
| `cmp_detection.png` | ink found at FPR 0.5 % (mean ± paired bootstrap SE): every model on the six ESRF items and on PHerc1447 |
| `pherc1447_w058_raw.png`, `pherc1447_w058_scored.png`, `pherc1447_w060_raw.png`, `pherc1447_w060_scored.png` | PHerc1447: CT, labels, A, B, C, D, D1, E, the official model, Reader V3 |
| `cmp_frag6_scored.png`, `cmp_frag6_raw.png` | Fragment 6 (an ESRF item): D and E beside the official model and Reader V3 |
| `cmp_qx58.png` | PHerc0211 QX58, whole: D1, E, the official model, Reader V3, each beside its depth-reversed reading |
| `fl_overview.png` | the First Letters sheets: each submitted image beside D1, E, the official model, Reader V3 |
| `fl_PHerc0343.png`, `fl_PHerc0306B.png`, `fl_PHerc0211_line2.png`, `fl_PHerc0846A.png`, `fl_PHerc0846B.png` | each sheet: its submitted image (credited), the CT, A, B, C, D, D1, E, the official model, Reader V3 |
| `alternates/fl_<sheet>_overlay_cyan.png` | the same, each map in cyan over the dimmed CT (the alternate style) |

## Records (`records/`)

| Path | What |
|---|---|
| `scores.json` | every score of the comparison (per item and sheet, means, paired differences), written by `../scripts/score_compare.py` from the maps |
| `runs.json` | every inference job: model, views, directions, renders, checkpoint, seconds |
| `fl_renders.json` | the First Letters sheets: source, mesh checksums, render size, normal orientation |

The official model's evaluation at step 75k: [`../records/official_ink_9um/`](../records/official_ink_9um/).

## Credits and terms

| What | Source | Terms |
|---|---|---|
| PHerc1447 surfaces, labels and renders (w058, w060) | [YoussefMoNader/ink-8um-pherc1447-surfaces](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) | CC BY-NC 4.0 |
| The official 9 µm model | [scrollprize/ink_9um](https://huggingface.co/scrollprize/ink_9um) | MIT |
| Reader V3 (Domenico Russo) | [DomRusso2/reader-v3](https://github.com/DomRusso2/reader-v3), [domenicor046/reader-v3](https://huggingface.co/domenicor046/reader-v3) | MIT |
| The First Letters meshes and submitted images (PHerc. 343: Erwin Nieuwlaar; 306B: Liam Warner and Nicola Bodill; 211: Priyank Aranke; 846A: Jeff Chen and David Chen; 846B: Brian Koenders) | each submission's source, linked in README.md | as each source states |
| The CT scans | Vesuvius Challenge open data | CC BY-NC 4.0 (`../../NOTICE.md`) |
