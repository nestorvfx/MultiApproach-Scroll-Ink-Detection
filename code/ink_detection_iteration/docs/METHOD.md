# Method

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

What each step does and why. The numbers behind each choice are in [METRICS.md](METRICS.md). The official sources it
follows: the PHerc. 1667 paper (arXiv 2606.29085), the ink-detection tutorial (https://scrollprize.org/tutorial5), the
`ink_9um` model card and its training configuration (https://huggingface.co/scrollprize/ink_9um).

## 1. The loop

The official reading of PHerc. 1667 (arXiv 2606.29085, "Ink detection: from fragments to sealed scrolls", Extended
Data Fig. 7): a model trained elsewhere found ink traces on the scroll without training on it; then rounds of *label
where text became visible → fine-tune on those labels → predict again*. In their ablation one column of text was
labelled and a second never was; text appeared in the unlabelled column round by round. The official tutorial
recommends the same route for unread scrolls.

Here:
- **Iteration 0** reads every sheet with four 9 µm approaches as stored (A, B, C, D) and E, their mean (§5).
- **Every later iteration** fine-tunes one approach — A by default — on labels of the training sheets (§6, §7) and
  reads every sheet again.
- **One sheet is held out** in the role of the unlabelled column: never labelled, never trained on, read every
  iteration. Letters appearing there are the evidence (§8).

## 2. Inputs

| Input | Source |
|---|---|
| The sheets | tifxyz meshes with their flattening (the official format), made a sample by `scripts/custom_sample.py` from `iterations/Custom/<sample>/sheets.json` (the release's example: `pherc0211/samples/PHerc0211/`); `archive.py` also reads extraction archives in the layout it describes |
| The scan | the scroll's CT on the public open-data bucket (CC BY-NC 4.0), level 0 — the volume the prize page lists — fetched only in the 128³ chunks the sheets pass through |
| A, B, C, D, D1 (E: the mean of A–D) | the release's `models/`, copied into `$INK_MODELS` (RUNBOOK.md step 2, or `scripts/setup.sh`; what they are and how they were trained: METRICS.md §4) |

The archive's extracted voxels (the first extraction's clean sheets, the main extraction's renders) are not model
input: the models were trained on complete surface volumes. Every sheet is rendered again from the scan, unmasked.

## 3. Render (`ink-iter render`)

Per sheet, `data/renders/<sample>/<sheet>/surface.zarr`, 33 layers × H × W, uint8:
- **Grid:** the flattened mesh resampled at the scan's pitch (one pixel per voxel: 9.362 or 8.64 µm), the construction
  of surface_extraction's `cleansheet` stage (for the first extraction checked against its clean sheet's size). A
  pixel's 3-D point is bilinear between its four mesh cells; its normal comes from the cell grid smoothed by 2 cells,
  with one orientation for the whole sheet: the face most of its cells face toward the scroll axis (`render.json`
  records that share). The axis decides only which face is the recto; each cell keeps the mesh's own orientation, so
  the depth order never reverses where the direction to the axis runs along the sheet (a rough axis, a crushed
  scroll, a tilted or kinked part).
- **Orientation:** the image (rows down, columns to the right) must show the recto — the side facing the axis — from
  the front, as the official meshes do (PHerc0139 GT windings, PHerc1667 flatboi meshes and merged unwrap): per mesh
  cell, right × down must point away from the axis. A mesh where fewer than half its cells do is refused
  (`recto_from_front` in `render.json`). Both extractions' archives were re-oriented on 2026-10-08. This is the
  official standard segment orientation (villa `vc_render_tifxyz.cpp`: V down-screen along +z, text readable, the
  geometric normal dP/dU × dP/dV toward the outside of the scroll; layer numbers grow in front of the surface, toward
  the scroll centre, `--flip-normals`).
- **Checked against the official renderer:** this render of an official mesh (PHerc0139 w025, 9.362 µm) against its
  official surface volume (`vc_render_tifxyz`, 28 slices): every layer correlates 0.91–0.93 with its official
  counterpart (mirrored: 0.0), layer L matches official slice L − 2 (the same depth direction; the mesh layer 16 at
  official 13.9, its centre 13.5), in-plane offset 1 pixel.
- **Layers:** layer *k* samples the scan at point + (k − 16) · normal, one voxel apart, trilinear. Layer 16 is the
  surface; the index grows toward the scroll axis, so the papyrus body lies at low indices — the depth convention the
  models were trained with. The models read the 17 layers centred on layer 16 (±75 µm).
- **Where the mesh has no cell** the render is 0; `valid.png` marks the surface. A sheet around which the scan stores
  no CT (outside its sample mask) is left out of the split.
- **Views:** `ct_surface.png` (mean of layers 15–17: the fibres) and `ct_max.png` (maximum of layers 13–19: bright
  deposits, where visible ink shows).

## 4. The split (`ink-iter init`)

- **Held out:** the largest sheet of at least 4 cm² (the prize's area): the validation sheet and the sheet a discovery
  would be claimed on. Never labelled, never trained on, read every iteration.
- **Training:** every other sheet. Each sheet is its own surface, rendered and read on its own.
- **Options:** hold out only a band of the sheet's rows (`--holdout-area MM2 --holdout-from top|bottom`,
  `--holdout-rows A:B`; the rest of the sheet trains, as in the official ablation); a guard radius
  (`guard.radius_mm`, off) blanks training pixels near the held-out sheet. The split can change (`init --force`) only
  before any label is drawn; it is recorded in `state.json`. Training sheets can be added at any time (`init
  --add-training`, recorded in `split_changes`): nothing enters or leaves the held-out evidence.

## 5. Iteration 0: five approaches, each with its rules

| Row | Approach | Model | Reading | Its rules: green / orange / red |
|---|---|---|---|---|
| 1 | **A** (config `ink9um`) | `ink9um_all1-w256/A_ckpt_035000.pth`, 256-px window | plain + 180°, each forward and depth-reversed | ≥ 0.75 / ≥ 0.6 / ≤ 0.28 |
| 2 | **B** (config `references`) | `ink9um_all1-p128/ckpt_035000.pth`, 128-px window | plain + 180°, each forward and depth-reversed | ≥ 0.743 / ≥ 0.6 / ≤ 0.307 |
| 3 | **C** (config `references`) | `ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth`, 256-px window, pretrained | 180° + vertical flip, each forward and depth-reversed | ≥ 0.765 / ≥ 0.665 / ≤ 0.27 |
| 4 | **D** (config `references`, `arch: r3d50`) | `ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth`: the PHerc. 1667 network (ResNet3D-50 + 2-D U-Net) trained like A, 256-px window | plain + depth ×1.25 with in-plane ×0.8 + 180°, each forward and depth-reversed | ≥ 0.75 / ≥ 0.615 / ≤ 0.26 |
| 5 | **E** (config `references`, `combine`) | no model of its own: the mean of A, B, C and D's probabilities (each the mean of its forward views), made from their iteration-0 maps (`approaches.write_combined`, `ink9um_views/E.npz`); never fine-tuned | theirs; its decoy the same mean of their depth-reversed views | ≥ 0.70 / ≥ 0.60 / ≤ 0.30 |

**One sample, fewer approaches.** A sample's `pipeline.yaml` may narrow this to some approaches (`approaches: [A, B, E]`):
- only they are read and shown, and the first is the main approach (iteration 0's images outside the grid, the
  default fine-tune, the folder names' reference);
- a combined approach (E) is the mean of those of its members the sample uses (at least two), at E's own thresholds;
- the automatic labels come from the approaches its `labels.auto_models` names;
- F adds up the approaches shown; it needs two or more, so with one approach the grid is its map beside its rules.

Every sample reads A–E by default. D1 is optional (its config entry is `optional: true`): a sample's pipeline.yaml
that names it (`approaches: [A, B, C, D, E, D1]`) reads it too, and F then adds its green and red.

- **Inference** (`ink9um_infer.py`, in `.venv-official`): the official recipe — model and preprocessing from the
  checkpoint, 17 layers centred on the surface, per-window robust normalisation, windows at 50 % overlap blended with
  the Hann weight (2 × 2 windows per pixel; `INK_INFER_OVERLAP=0.75` reads with 4 × 4, for comparisons), sigmoid — each view a transform of the render and its inverse on the map. Every model is loaded
  once, each view computed once, each batch added to the map in one scatter; stored maps are reused view by view.
  18 passes per sheet. D is a different network: `ink9um_infer.py` builds it through `ink9um_r3d.py` (vendored from
  ink9um_train), which the official `configure_model` calls for a model with `arch: r3d50`.
- **The grid** (`<short>__compare.jpg`, 3 rows of up to 4 panels, 1/4 resolution per side, 10 mm scale bar; config
  `compare.columns`): per approach its map | its rules on the CT surface, A and B in the first row, C and D in the
  second, E in the third, then **F**.
  - **F** (config `compare.tier_sum_panel`) is one panel: the green and red of A–E added up on the CT surface.
    - Light to dark green / red shows how many approaches mark a pixel (one ... all five).
    - Magenta marks pixels some approaches call green and others red.
    - Its title and `report.md` give the area per count, the union, the sum of the greens and the conflict area.
    - It is not a reading of its own, and grid-marks never reads it.
  - **The map** is its within-sheet rank (the mean of its views' ranks, ranked again): black up to the sheet's
    median, white in its top 0.5 %, a squared ramp between. All five maps mark the same share of the sheet, so they
    compare directly.
  - **The rules** use the approach's probability (the mean of its forward views): smoothed by a Gaussian of 0.05 mm
    at or above green = almost certainly ink, at or above orange = very likely ink; its maximum within ± 0.27 mm at or
    below red = almost certainly not ink. Only the approaches of config `labels.auto_models` make labels (§6); the
    others' rules are pointers. D's red finds little (2.7 % of the no ink on the labelled items): its ink tiers are the
    useful ones.
- **The label-free cut** (`compare.cut_fdr`, nominal 1 %): the depth-reversed reading is the decoy; the lowest score
  at which (decoys + 1) / targets ≤ 1 %. Its share of the sheet per approach is in `report.md`.
- **Agreement:** for each pair of approaches, the share of one's top 1 % that lies in the other's (chance 0.01).
- **Numbers:** `<short>__approaches.json` and `history/iter_00/report.md` (per approach: share above 0.5, the cut's
  share, the areas of its rules' tiers).

From iteration 1 on, an iteration fine-tunes one approach (A by default) or several on the same labels (`next --model
A,C`). The grid shows each approach's newest maps — the fine-tuned ones marked "fine-tuned", the others as last
made — each with its own rules (their thresholds were measured on the stored models). E is made again from its
members' newest maps whenever an iteration fine-tunes one of them (its title names the fine-tuned members), and F adds
up the newest rules. Every image outside the grid
(the drawing's background, the prediction, the overlay) shows the iteration's model (the first of `--model`); the
held-out progress image shows every fine-tuned approach in every iteration, beside its stored model.

### 5.1 The optional second grid: test-time views (`ink-iter tta`)

Off by default. `ink-iter tta <scroll> [--iteration k] [--sheets S1,S2]` reads A, B, C and D through 20 test-time views and draws
`<short>__tta.jpg` beside the grid. Each reading is its map (the within-sheet rank, as in the grid) beside its green
and red on the CT surface, with no orange. Code: `src/ink_iter/tta.py`; settings: config `tta`.

- **The views** (forward only): the 8 symmetries of the square; in-plane ×0.8 / 0.9 / 1.15 / 1.3; depth ×1.25 with
  in-plane ×0.8; depth ×0.85 / ×1.15; the 17-layer window moved −2 / −1 / +1 / +2 layers; blur 0.8 px.
- **The readings:**

| Panel | Reading | Green / red |
|---|---|---|
| **AM** | A, the mean of its 20 views' probabilities | green ≥ 0.715, red ≤ 0.28 (A's rule structure) |
| **AU** | A, the union of its 20 views' rules | green where any view's green (≥ 0.75), red where any view's red (≤ 0.28) and none green; the map is the views' maximum |
| **BU, CU, DU** | the same union for B, C, D | each at its approach's own thresholds |
| **All** (one panel, config `tta.union_panel`) | AM, AU, BU, CU and DU together | green where any marks green, red where any marks red; magenta where one marks green and another red |

The green and red are shaded by agreement, light (one) to darkest (five or more): in AM, AU, BU, CU and DU by how
many of the source's 20 views mark the pixel (AM: A's views); in All by the five panels' view counts summed and
divided by 5, rounded down, at least 1 (10 views of one approach alone = shade 2).
Magenta marks disagreement: green and red votes on one pixel (in AM–DU the approach's own views; in All the panels').
Its 5 shades are the weaker side's, min(green shade, red shade): green 5 with red 1 is magenta 1, green 4 with red 4
is magenta 4.

- **The models:** each approach as iteration k shows it: as stored in iteration 0, its newest fine-tune later (the
  thresholds were measured on the stored models, as in the main grid). Output: `history/<iteration folder>/<split>/
  <sheet>/<short>__tta.jpg` and `__tta.json`; `latest/` only for the current iteration. The 20 maps are reduced per sheet to
  their mean, maximum and per-view green / red counts (`history/iter_k/_sheets/<sheet>/tta/`). `compose` and `redraw`
  draw the grid wherever these exist.
- **Measured** on the 8 sentinel items, forward reading only
  (`../ink_detection/ink9um_train/experiments/tta20/README.md`). Green found = the share of the labelled ink; real
  errors = wrong green farther than 0.1 mm from labelled ink, as a share of the green. Red found = the share of the
  labelled no ink; red wrong = the share of the red that is labelled ink.

| | Green found | Green real errors | Red found | Red wrong | The approach's production reading: green / real errors; red / wrong |
|---|---|---|---|---|---|
| AM | 37.2 % | 0.45 % | 23.5 % | 0.07 % | A: 29.7 % / 0.46 % (the same pixels); 23.2 % / 0.25 % |
| AU | 48.1 % | 3.1 % | 49.2 % | 1.52 % | A: 30.7 % / 0.5 %; 23.2 % / 0.25 % |
| BU | 32.8 % | 1.4 % | 42.7 % | 1.45 % | B: 17.0 % / 0.3 %; 16.2 % / 0.16 % |
| CU | 43.0 % | 2.6 % | 37.3 % | 0.79 % | C: 28.1 % / 0.4 %; 16.1 % / 0.02 % |
| DU | 51.3 % | 2.2 % | 9.8 % | 0.75 % | D: 32.5 % / 0.3 %; 3.0 % / 0.00 % |

  - AM was set to A's real-error rate, so it finds more at the same purity.
  - The unions find 1.5–1.9× the ink at 5–10× the real errors, most of them on the small ESRF items. Their red
    finds 2–3× the no ink at 5–50× the wrong red, about half of it inside strokes.
  - AM's red keeps A's coverage with a third of its wrong red.
  - AM's threshold was chosen on the same items, so its gain is optimistic. Leaving each scroll out, it held on four
    of five scrolls.
- **Not done:** the search for the best combination of views per approach (`combo_search.py` there) was started but
  not completed. These five readings are the measured ones, not the proven best. In that search's two completed
  steps, B's 2-view reading (depth ×1.25 / in-plane ×0.8 + transpose) reached 26.2 % at B's purity.

## 6. Labels

### 6.1 Drawing

Labels are drawn on the **training** sheets only, on the map panels (left column: A, B or C) of
`latest/training/<sheet>/<short>__compare.jpg`. `ink-iter grid-marks <scroll>` (local machine or machine) maps the marks
back to the sheet — each panel shows the whole sheet at 1/4 resolution, so a mark becomes 4 × 4 voxel blocks — and
paints them into `latest/training/<sheet>/<short>__draw.png`: the sheet at full resolution with A's map in gray (black
at 0.25 and below, white at 0.75 and above: the same gray means the same probability in every iteration), the marks
on top. From then on the drawing can also be painted directly. Each new iteration repaints the drawing on its A and
keeps every mark. The rules panels, the title bands and marks on the held-out sheet are never read.

Marks drawn on a later iteration's grid are read as the difference from that grid as delivered
(`development/grid_diff_marks.py <sample> <sheet> --k <iteration>`) and added to the earlier marks. Where the two
overlap, ink wins over red, and a stroke marked green before and blue now (or the reverse) is blue: the whole
letter keeps all its strokes and its box.

| Paint | Means | Training learns |
|---|---|---|
| green `#00C800` | **certain ink**: a stroke you can see (part of a letter, or all of it) | ink; nothing within 1 mm of it becomes automatic no ink (the rest of its stroke may be there) |
| orange `#FF8C00` | **very likely ink** | nothing: protected from the automatic labels |
| red `#FF0000` | papyrus **certainly without ink** (a bright false positive, the gap between lines) | no ink, anywhere, also next to green |
| blue `#0064FF` | a **whole letter**: every stroke of it | ink; every unpainted pixel inside the letter's bounding box is no ink (strokes within 0.5 mm are one letter) |

- Opaque, hard brush; saturated colours only (down to 35 % saturation); specks under 4 pixels are dropped. Paint over
  with gray or erase to remove a mark. Any editor that saves PNG at the original size (no resizing, cropping or JPEG).
- **How to label:** conservatively — strokes visible in more than one view (`__prediction.png`, `__overlay.jpg`,
  `__ct_surface.jpg`, `__ct_max.jpg`, `__render.jpg` share the grid). Green what you see, blue only when every stroke
  of the letter is painted, orange where unsure, red where sure there is none. Rows of letters run along the
  horizontal fibres; on average the rows are about a letter's height apart and the gaps hold little ink
  (METRICS.md §6), so red between rows is mostly right.
- **Moving the files:** `python scripts/sync.py pull|push root@<host> <port> <scroll>`. `pull` downloads only content
  not yet on the local machine; a drawing changed since the last sync is kept as `<short>__draw.local-<time>.png`.
  `grid-marks` copies every marked image to `drawing_backups/`; so does every new iteration before it repaints a
  drawing.

### 6.2 From drawings to training labels (`labels.py`)

| Pixel | Label |
|---|---|
| green or blue | ink |
| red | no ink |
| orange | ignored |
| unpainted inside a whole letter's box | no ink |
| automatic ink (`--auto ink` / `all`) | ink |
| your green or blue under your red or a letter box | ink: among your marks ink wins |
| automatic ink under your red, a letter box or orange | no ink (orange: ignored): what you drew wins over the automatic labels (2026-10-26) |
| unpainted within 1 mm of a green stroke (the band) | ignored |
| automatic no ink (`--auto no-ink`, the default, / `all`) | no ink |
| the 3-pixel rim just outside every ink mark, unless painted red | ignored (EduceLab's label-boundary filtering, arXiv 2304.02084) |
| everything else, off the surface, in a guard zone | ignored |

- **Automatic labels** come from the rules of one or more approaches (`--auto-models`, default A) as one iteration
  left them (`--auto-from`, default the current one — as each official round's pseudo-labels came from the round
  before; each approach's newest maps up to it), seeded. With several approaches: ink where any one's green is, no
  ink where any one's red is, and a pixel one calls green and another red is left out. Only on the sheet's own
  surface, and only where the whole ± 0.27 mm square around the pixel is that surface (`labels.auto_edge_margin_mm`;
  the cleanest labels): nothing in or near a hole, the sheet's edge or a cell the extraction filled over a hole.
  (The rules panels are less strict: red there needs half of its window on the sheet.) `--auto-sheets S[,S]` takes
  them from those training sheets only; the others train on their drawings alone. Drawn marks count everywhere:
  - **no ink** (default): the red pixels, gathered in 1 mm discs beyond the bands, up to 3 × the sheet's ink; when
    the sheet holds less, all of them. The
    official trainer samples every supervised window evenly and its Dice term pushes ink-free windows down; all of
    the red (a large part of a sheet) would make nearly every batch ink-free. At 3 × the ink, ink is 25 % of the
    supervision, its share in A's training data.
  - **ink** (`--auto ink` / `all`): the green, each approach at its own threshold (`--ink-level` sets one for all);
    `--auto-ink-tier orange` takes each approach's orange too (A ≥ 0.6, C ≥ 0.665). Off by default: ink labels from
    the model's own maps tend to raise the depth-reversed reading with the forward one (METRICS.md §6). The ink-share
    cap (§7) drops the least certain first (the smallest margin above the threshold).
  - The no-ink pool is each approach's red at its own threshold, exactly as the grid shows it; it is never loosened.
  - **The no ink from its own source** (`--no-ink-from K --no-ink-models A,B,C,D --no-ink-level x`, only when
    named on the command line): the pool is then those approaches' red in iteration K's maps, at or below x everywhere within
    the rule's ± 0.27 mm, less where one of them calls green there; the ink comes as set by `--auto-models` /
    `--auto-from`, and wins over that red.
  - `--partial-band-mm x` sets the band around your green strokes kept free of automatic no ink for one run (default
    1 mm since 2026-10-18: 3 mm, about a letter, kept most automatic no ink out; e.g. 3 when the green
    marks are small parts of letters).
  - `none`: the drawings alone. A sheet without ink labels gets no automatic no ink.
- **The automatic labels from the TTA readings** (`--tta-labels`, §5.1; config `tta.labels`; replaces `--auto`):
  - ink: pixels at least 2 of the 80 views (A–D × 20) mark green (`--tta-ink-views`; 1 = any view, the full union);
  - no ink: pixels at least 4 of the five panels (AM, AU, BU, CU, DU) mark red (`--tta-red-panels`), only where the
    whole ± 0.27 mm square is the sheet's own surface (away from its edge, holes and filled cells);
  - amount: each sheet takes from its own pool up to 3 × its ink (drawn + automatic) less its drawn no ink (red,
    letter boxes); what all sheets together still lack for 3 × the total ink is borrowed from the sheets with pool to
    spare, in proportion to their spare (`--tta-no-borrow`: own sheet only). Your marks win over these labels
    wherever drawn (your red keeps automatic ink out);
  - `--auto-sheets S1,S2`: the TTA labels on those sheets only; the others train on their drawings alone, or not at
    all without one;
  - from iteration 0's TTA maps by default (`--tta-from`); the folder says `_ttaJJvNrM`.
- **An earlier iteration's labels underneath** (`--base-labels K`): the labels iteration K trained on (its
  `labels/<sheet>/<short>__labels_used.png`), every pixel kept, with the drawings and the automatic labels of this run
  added on top (an earlier ink pixel stays ink). Used to train another approach on what one approach was trained on plus
  its own automatic labels.
- **Why partial strokes are kept apart from their surroundings:** positive labels alone make "ink everywhere" the
  cheapest fit; a ring of no ink around a partial mark teaches the letter's unmarked strokes as no ink. Ignoring the
  band and taking negatives from an independent confident source follows partially-labelled segmentation (Fischer et
  al., MELBA 2024; Niitani et al., CVPR 2019) and the official recipe's "strokes and the clean background around them".
- **Check before training:** `ink-iter labels <scroll>` prints the areas by kind and writes
  `<short>__labels_check.png` (ink green, no ink red, ignored dimmed). `next` and `experiment` keep
  `__labels_drawn.png`, `__labels_used.png` and `__labels.json` per sheet with the iteration they made.

## 7. Fine-tuning (`ink-iter next`, `experiment`)

Every iteration fine-tunes one approach — **A** by default, B, C or D with `--model` — or several, each once on the same
labels (`--model A,D`: one run each, `runs/<sample>/<folder>_<approach>_ink9um/`); the next iteration continues the
same approaches unless told otherwise. Each starts from its own newest fine-tune. With `ink9um_finetune.py` +
`ink9um_job.py`, in `.venv-official`: the official trainer and recipe (`villa/`, `aligned21_hybrid_3d2d`; all three are this recipe's network, the window
taken from the checkpoint) with these changes:

| Setting | Value | Why |
|---|---|---|
| Start | the approach's newest fine-tune (`--from k`; `0` = the approach as stored), weights only, fresh optimiser and schedule | iterations build on each other; `--from 0` makes a model depend only on the labels |
| Weight average (EMA) | decay 0.99, starting from the loaded weights | the official inference predicts with it; the trainer's own average began at random initialisation (fixed in `start_from_checkpoint`) |
| Optimiser | the recipe's SGD (momentum 0.99, Nesterov, gradient clip 1.0) at 2e-3, a warm-up of 10 % of the run (at least 100 steps), cosine to 0 (until 2026-10-25: 1e-4, 30 warm-up steps) | 1/5 of the from-scratch peak (2026-10-25: twice the 1/10 that is the best fine-tuning peak for pretrained nnU-Nets with this optimiser in Wald et al., CVPR 2025: 1e-3 > 1e-2, 1e-4); at 1e-4 the fine-tunes fitted their labels only partly; the from-scratch rate (1e-2) shifts the whole output toward ink on a few labels |
| Batch, steps | 16 windows of 17 × 256 × 256, `--steps` (default 300; per approach: `--steps A=300,C=300,B=500`) | |
| Ink share | ink ≤ 25 % of the supervised pixels; the least certain automatic ink leaves first; drawn ink never (`--max-ink-share x` for one run, 0 = off) | the model's training share; more teaches "ink is common here" |
| Drawn weight | every drawn pixel (green, blue, red, letter box) weighs 4 automatic labels in the BCE (`--drawn-weight`) | your marks lead; carried in the supervision mask (`villa/VENDORED.md`, "Changes") |
| Augmentation | the official `spatial_only`: in-plane flips and 90° turns, depth order kept; `experiment --augmentation curated`: the graph the stored models were trained with (`ink9um_augment.py`, on the GPU: free rotation and scale, 90° turns, transposes, smear, illumination, gradient, blur, noise, sharpening, contrast, low resolution, gammas); `--geom-aug default` (with curated): approach D1's geometric, contact and ink augmentation before that graph (`ink9um_geom_aug.py`, §7.1) | the fine-tune keeps the invariances the models were trained for; D1 was trained with both |
| Depth | the 17-layer window shifted ± 2 layers at random (the recipe's); `--depth-jitter n` ± n; `--depth-warp n` (with curated): each window re-sampled along depth by a smooth field of up to ± n layers (`ink9um_depthwarp.py`) | a mesh can lie off its sheet's face by several layers, and by different amounts across a sheet |
| Anchor, trained layers | off; `--anchor spd --anchor-strength λ`: Selective Projection Decay (Tian et al., NeurIPS 2024) after every step, a layer whose gradient disagrees with its way from the start pulled back; `--train-only stem` (the first 3-D layers: A/B/C `depth_fusion`, D `backbone.conv1/bn1/layer1`) or name prefixes; `--optimizer`, `--weight-decay`, `--lr` | keep what the stored model knows while it learns the labels |
| D | the PHerc. 1667 network (`arch: r3d50`, built through `ink9um_r3d.py`'s hooks, activation checkpointing) with its own optimiser at 1/5 of its training peak: AdamW 6e-5, weight decay 0.01 (until 2026-10-25: 3e-6) (config `references` D `finetune`) | A's SGD rate does not carry over to the network trained with AdamW |
| Seed | the recipe's 42; the environment variable `INK_FINETUNE_SEED` sets another (seed studies), recorded in the run's summary | reproducible runs; run-to-run spread measurable |
| Data | each labelled training sheet's render, 21 layers around the surface, as one official segment | |
| Loss | the recipe's BCE (label smoothing 0.5) + Dice | |

The fine-tuned model then reads every sheet with its approach's views (both directions); the other approaches stay
as last made. The run is kept in `runs/<sample>/<folder>_ink9um/`.

- **`ink-iter experiment <scroll> --name N`:** the same fine-tune and reading into `experiments/<name>/`, without
  starting an iteration (for trying labels, steps, `--blend b` = predicting with (1 − b) × fine-tuned + b × stored, the
  WiSE-FT weight average of Wortsman et al., CVPR 2022). It takes `next`'s label options (`--auto …`,
  `--auto-ink-tier`, `--partial-band-mm`, `--max-ink-share`). `ink-iter promote <scroll> <name>` makes it the next
  iteration as it is, its folder named and its record written as `next` would. A step count cannot be resumed into
  another: the learning rate's cosine runs to 0 over the run's own steps, so each step count is its own run. With `--checkpoint <file> [--title T]` it only reads: those weights of the approach `--model`
  (e.g. a fine-tune from the archive) on every sheet, with the approach's views and rules; no labels, no training, not
  promotable. `--on <scroll>` reads another scroll's sheets instead (their renders must be on the machine, e.g. the
  archive's first extraction of the same scan), with `--checkpoint` or the approach as stored.
- **Recording:** each iteration's `history/<folder>/report.md` says how it was made (the model and its starting
  weights, steps, drawings, automatic labels, the experiment it was promoted from); `history/LINEAGE.md` lists all
  iterations; the folder name says what differs from A continuing on its own labels:
  - `_from_JJ`: started from iteration JJ's weights, not the approach's newest (its last fine-tune, or as stored);
  - `_labels_LL`, `_noauto`: the iteration whose maps gave the automatic labels, or none;
  - `_C`: the approach fine-tuned instead of the main one; the main one is named too (`_A`) once another approach
    was fine-tuned before;
  - `_baseKK`: on top of the labels iteration KK trained on;
  - `_autoAC`: the automatic labels from those approaches' rules instead of the configured `labels.auto_models`;
  - `_Fgreen`: the automatic labels were F's green only, i.e. every approach's green with no automatic no ink
    (`--auto ink --auto-models` all of the sample's approaches); `_green`: some approaches' green only;
  - `_redJJ<approaches><level>`: the automatic no ink from its own source, those approaches' red in iteration JJ at
    that threshold (`_Fgreen_red00ABCD0.29`: F's green + the red of A–D as stored at 0.29);
  - `_orange`, `_inkL` (automatic ink at the level L, `--ink-level`), `_bandX`, `_wN`, `_llm`.

  "The main approach" stands for A on a sample whose pipeline.yaml names another. `rollback`
  removes later iterations; `redraw` rebuilds every image from the stored maps.

### 7.1 D1's fine-tune: the curated graph + the geometric, contact and ink augmentation

A, B, C and D were trained with the curated graph but are fine-tuned here, by default, with the official
`spatial_only` (flips and 90° turns): D, B and A in PHerc0211's iteration 1 used
it. Approach D1 (2026-11-12, `../ink_detection/ink9um_train/experiments/all1_r3d50_geom/README.md`) is D's network
and data trained with the curated graph **and** ink9um_train's geometric, contact and ink augmentation
(`INK9UM_GEOM_AUG=default`). Its fine-tune keeps both, so it is trained on its labels under the same variations it
was trained for, not only flips and turns:

| | A-D (default) | D1's fine-tune |
|---|---|---|
| Augmentation | `spatial_only`: in-plane flips, 90° turns | `curated`: the stored models' GPU graph (free rotation and scale, turns, transposes, smear, illumination, gradient, blur, noise, sharpening, contrast, low resolution, gammas) |
| Before the graph | – | `geom_aug default` (`ink9um_geom_aug.py`): the ink's contrast (sign, strength), the next winding laid in contact (a real sheet from another window of the batch, in front or behind, fused to a few layers of air), the flattened mesh's distortions (voxel size, writing size, sheet thickness, depth offset, in-plane warps), oblique sampling, low-pass (an over-retrieved phase reconstruction, a depth blur); at most two strong draws per window; on the GPU, on the raw batch, labels kept true |
| Depth | ± 2 layers (the recipe's jitter) | the same, plus geom_aug's depth offsets and depth blur |
| Optimiser, steps, EMA, ink share, drawn weight | the approach's (§7 table; D: AdamW 6e-5, weight decay 0.01) | the same as D |

How to use it:

- **Any approach, one experiment:** `ink-iter experiment <scroll> --name N --model D --augmentation curated --geom-aug
  default` (also A, B or C). `--geom-aug` takes `default` (D1's mix), a JSON file or string over it (e.g.
  `'{"contact": "off"}'`), or `off`; it needs `--augmentation curated` (the fine-tune refuses it otherwise).
- **Every fine-tune:** config `ink9um.finetune_augmentation: curated` and `ink9um.finetune_geom_aug: default`
  (both off by default: the iterations so far are reproduced as they were made).
- **Per approach:** an approach's `finetune` block in config `references` may carry `augmentation` and `geom_aug`
  (over the configured defaults; the command-line options over both). The D1 entry of
  `config/iteration.yaml` (`optional: true`: read on a sample whose pipeline.yaml names it; its weights in
  `$INK_MODELS/ink9um_all1-r3d50-geom/`) carries `augmentation: curated, geom_aug: default` with D's optimiser, so
  `next --model D1` and `experiment --model D1` fine-tune it as it was trained. Named in a sample, it is read at
  iteration 0 like B, C and D (its own pair of panels; E stays the mean of A-D), at its own rules (green 0.785,
  orange 0.625, red 0.245; `../ink_detection/ink9um_train/experiments/d1_eval/README.md`).
- **Recording:** the run's `finetune` record (`state.json`), the report's training line and the iteration's report
  name the geom_aug spec; the job (`ink9um_job.py`) installs it on the curated graph's class before the trainer
  starts and prints which sections are on (`geom_aug: ink, contact, lowpass, oblique, flatten on`).

The code is ink9um_train's `geom_aug.py`, vendored unchanged below a header (`src/ink_iter/ink9um_geom_aug.py`;
`tests/test_finetune_options.py` checks the copy against the original when both are present). Its design, physics
and evidence: `../ink_detection/ink9um_train/experiments/contact_flatten_aug/README.md`.

In the release: D1@it1, PHerc0211's iteration 1 (`../../../pherc0211/README.md`): D1's 20k–25k average fine-tuned on the
labels D, B and A trained on (500 steps × batch 8 = the recipe's 250 × 16, AdamW 4.24e-5 = 6e-5 × √(8/16), weight
average 0.995, warm-up 200, depth jitter 2, seed 42) with `augmentation: curated` + geom_aug `default`
(`development/add_fine_tune.py PHerc0211 D1 --steps 250 --batch 8`).

## 8. Reading the results

- **The held-out sheet is the test.** Letters that appear there, in rows along the fibres, on papyrus nothing was
  trained on, are the evidence that the loop recovers ink rather than copying labels.
  `latest/validation/<sheet>/<short>__progress.jpg` shows every iteration's model side by side on one scale.
- **Drift:** the held-out sheet's share of the model above 0.5 (`report.md`, `LINEAGE.md`). A fine-tune that raises it on
  every sheet has learned "ink is common here", not strokes.
- **The decoy:** a real stroke is absent from the depth-reversed reading. Judge iterations by blind reading against
  that control, not by map statistics alone (METRICS.md §6).
- **The flattened image shows the recto from the front** (§3), so letters are never mirrored; which end of the scroll
  is its top is not known from the scan, so they may read upside down (turn the image 180°).
- **The statistics describe the maps, not accuracy.**

## 9. Not part of this pipeline

- Filling the meshes' small holes before rendering (holes cost ink found near them, METRICS.md §6).
- Label-free adaptation of the models to a prize scan; mixing the original training data into the fine-tune.
- Scoring each iteration's model on public ground truth.
- A size constraint or a positive-unlabelled loss for partial strokes (Kervadec et al., MedIA 2019; Kiryo et al.,
  NeurIPS 2017): both need changes to the official trainer.
