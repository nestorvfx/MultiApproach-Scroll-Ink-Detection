# Method: pretraining data and masked-reconstruction pretraining for A

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

_A = the production 9 µm ink model, `ink9um_all1-w256` (official `vesuvius_unet_3d_stem_2d`, 17 × 256 × 256 window
at ~9.6 µm, 47.9 M parameters; `../ink9um_train/experiments/all1_refit/README.md`). This package pretrains that exact
network without labels on every usable scroll scan, then hands the weights to A's own supervised recipe. Tags:
VERIFIED (measured or read from the source), ESTIMATED (reasoned, method given)._

## 1. Why, and what is pretrained

- **The gap pretraining targets.** Our ink models fit their training scrolls far better than new scrolls, and the
  prize scrolls are new scrolls in a scan format few labels cover. Self-supervised pretraining on the prize scrolls'
  own CT (and every other scan) is the one way to show the network those scans before fine-tuning. In the literature
  the gains are small in-distribution with plenty of labels (OpenMind, 114 k 3-D volumes: +0.44 Dice for a CNN) and
  larger under distribution shift and with few labels (TTT-MAE, REMEDIS, Wald et al. 2024).
- **The network is A's, unchanged** (the official builder with A's config, `configs/reference/
  all1-w256_train_config.json`). During pretraining only the final 1×1 head differs (32 → 17 channels: each
  pixel's depth profile instead of one ink logit). The export puts a freshly initialised ink head back (`export.py`).
  Fine-tuning is A's recipe with `checkpoint` + `weights_only` set (`finetune.py`), so it differs from A in its
  initial weights only.
- **Why flattened sheets, not raw cubes.** A reads 17 layers along the sheet normal, then works in the sheet's
  plane. Pretraining on raw cubes would teach its 2-D layers cross-sections of the roll at random angles, which
  fine-tuning never shows it. And at A's 2.46 mm window a flat cut leaves the 163 µm slab wherever the sheet's
  radius of curvature is below ~9 mm (edge) to ~18 mm (corner), so the stacks must follow the surface.

## 2. Data

### 2.1 Which scans (configs/volumes.json)

Every volume with an official m7 surface prediction (`docs/DATA_SOURCES.md` §3.2), 41 in all, each processed at the
pyramid level whose voxel lies in the prize range:
- **27 survey scans** at level 0 (8.64 / 9.362 / 9.366 µm): the 22 prize-eligible volumes, PHerc1447, and the survey
  scans of PHerc0139, 0500P2, 0814 and 0841;
- **14 scans of 2.2–2.4 µm** at level 2 (8.86–9.61 µm): PHerc0009B, 0332, 0343P, 0500P2, 0814, 0841, 0846A, 1203,
  1299, 1451, MAN5, MANB, MANBp, Paris 4.

Each volume's share is set by its extraction budget (configs/extract.json `area_per_volume_cm2` x the volume weight in
configs/volumes.json: 1.2 for the 22 prize volumes, 0.8 for the others), and pretraining samples volumes in proportion
to their usable crops (`volume_weights: "area"`): about three quarters of the crops come from the prize scrolls.
Volumes whose plan ran out below the budget (small pieces: PHercMANBp, 0343P, the 0500P2 scans, MAN5, 0009B) get
their smaller share, not an equal one: equal shares would show a 4 cm2 piece ~100x as often per cm2 as the rest.
Not read (no m7): the Diamond 7.91 µm and 1.129 µm scans, PHerc1667 2.399 µm, the PHerc0139 2.4 µm scans, the
PHerc0009B / 0343P / 1451 survey scans. They need an m7 generated with the official `scrollprize/surface_m7_nnunet`
first. Fragments are not read: Fragment 6 is a sentinel, and Fragments 1–5 are A's labelled data already.

### 2.2 Held out: the sentinel (configs/sentinel.json → configs/exclusions.json)

The papyrus A and the 128-px model were evaluated on never enters pretraining:
- the official validation regions of PHerc0139 w016, PHerc0814 46527 and PHerc1667 w029;
- PHerc Paris 4 w02, every scan of it.

**How a zone is built.** The bounding box of the item's official segment mesh on each volume (the whole segment, not
only its region), grown by 2 mm, in that volume's level-0 frame. `ink256pt exclusions` reads the meshes.

**How it is enforced:**
- the planner drops every site whose box could reach a zone in any orientation (VERIFIED: 256 of 803 sites on the
  PHerc0139 survey scan, 367 of 1,432 on Paris 4, 134 of 801 on the PHerc0814 survey scan);
- the renderer masks any pixel inside a zone;
- extraction refuses to run without `exclusions.json`, and refuses a plan made under other zones (each plan records
  the zone file's sha256).

### 2.3 How much per scan, and in all

**The budget** is `area_per_volume_cm2` × the volume's weight: 450 cm² × 1.2 = 540 cm² for the 22 prize volumes and
450 × 0.8 = 360 cm² for the others, about 1–2 % of a scroll's papyrus. Small objects stop earlier, when their sites run
out. **The run (pt1):** 17,234 cm² in 63,389 patches, 376.5 GB stored; 6 small pieces ended below budget.

**Why that much** (ESTIMATED):
- 3-D self-supervised gains level off around 10¹¹–10¹² voxels of diverse data:
  - OpenMind: dropping from 114 k to 65 k volumes cost nothing;
  - VoCo: 10 k → 160 k CT gave "marginal" gains;
  - CEM500K: curated diversity beats volume.
- ≈ 1.7 m² ≈ 0.4 TB of 21-layer patches (≈ 22 MB/cm² stored) is ≈ 5 × 10¹¹ voxels.
- The run stopped at 21,890 steps × 64 = 1.4 M crops, about a quarter of the 5.55 M crop positions: no part of the
  set was seen many times, and more data could not have been visited.

**What it costs to fetch:** only the m7 and CT chunks around the chosen sites, never whole volumes. S3 traffic is
≈ 4 × the stored output, VERIFIED.

## 3. From m7 to rendered sheets (local mesh fitting; no voxel separation, no global unwrapping)

The scrolls are crushed: their windings are not circles about the scroll axis. A cross-section of PHerc0846A's m7
shows layers sweeping several spacings within 60° of arc, folding into U-turns and running parallel to the radius in
places. So every site gets its own frame.

1. **Overview** (`overview.py`), from one coarse CT level (~150 µm; 150 MB for a survey scan, up to 2.5 GB for a 2.4 µm
   scan), streamed through the GPU in 64-slice blocks:
   - the material (Otsu threshold);
   - the scroll axis (per-slice centroid, smoothed over ±1 mm);
   - the radii;
   - a material map per (slice, 5° sector, radial bin).
2. **Plan** (`plan.py`): site centres in cylindrical cells over the scroll:
   - 6 mm of height, 4 mm radial shells from 25 % of the outer radius, ~8 mm of arc;
   - 5 mm left out at both ends;
   - cells with ≥ 15 % material only;
   - minus the exclusion zones;
   - stratified random order, so any prefix covers the scroll.
3. **Frame** (`sheetfit.local_frame`, GPU):
   - The m7 in a 1.6 mm cube at the centre gives the sheets' normal n0: the dominant eigenvector of the structure
     tensor of its smoothed gradient.
   - It also gives a coherence (λ1 − λ2)/(λ1 + λ2). Sites below 0.35 are skipped.
   - t1 = the axis projected onto the plane, t2 = n0 × t1.
4. **Fit** (`sheetfit.fit`, GPU). The m7 is sampled on a 6 × 6 mm box (4-voxel cells), ±2 mm along n0 (1-voxel steps),
   from a GPU pool of exactly the chunks the box touches. Then:
   - **crossings:** runs of surface voxels along each depth column, at their centres; runs cut by the box's ends and
     runs thicker than 0.8 × the layer spacing (pressed pairs) are dropped;
   - **seeds:** histogram peaks in nine blocks (3 × 3). The strongest block's sheets grow first; another block's seed
     that no grown sheet explains becomes a new sheet. All sheets then grow together, each in rings from its own
     block, taking the nearest crossing within 0.35 spacing of a normalised-convolution prediction (conflicts go to
     the nearer), with two refinement passes;
   - **gates:** a cell is cut where support is low, the slope against the frame exceeds 45°, two sheets come within
     0.3 spacing (a jump) or a step to a neighbour exceeds 0.35 spacing. The largest connected piece counts if it is
     ≥ 12 mm² and ≥ 3 mm a side.
   - Multi-block seeding doubled the sheets per site (VERIFIED, PHerc0846A: 26 / 13 against 10 / 4 with one block).
5. **Unwrap and render** (`render.py`, GPU):
   - **grid:** rows one voxel apart along t1; columns one voxel of arc apart along the sheet; one normal orientation
     per sheet, toward the scroll axis;
   - **layers:** 21, one voxel apart, trilinear from a GPU pool of the CT chunks. This is the convention of A's
     training data: the papyrus body at low indices, the m7 surface at layer 10.
6. **Texture gate:** 16-px blocks whose surface layers have a grey-level standard deviation below 5 are dropped;
   a sheet that loses over half its area is dropped. This removes featureless m7 detections (a container wall, a flat
   band). Measured: papyrus blocks ≥ ~7, median 11–29 per patch; a featureless PHerc1218 sheet 3.6.
7. **Store** (`store.py`):
   - per sheet, a zarr v2 group: image 21 × H × W (blosc zstd), the valid mask, and the 256 × 256 crop origins with
     ≥ 85 % valid pixels (stride 32);
   - index.jsonl and state.json per volume;
   - extraction stops at the budget and resumes where it stopped.

**Measured on the development box (VERIFIED, 2026-10-05):**
- **Every one of the 41 volumes extracts** (4 sites each): 468 cm², 1,779 patches, 10.2 GB.
  - Yield is 2.9 cm² per site on average, empty sites included; per volume 0.4–27.6 cm² from 4 sites.
  - Small fragments yield least: PHerc0009B at 2.4 µm, 0490A.
  - Three volumes in parallel used ≤ 5.4 GB of GPU memory in all.
- **Time:** ~7–10 s per productive site: CT download ≈ 3–5 s at ~85 MB/s, fit ≈ 1.5 s, render ≈ 0.5 s.
- **Against official meshes** (`ink256pt qa-mesh`; PHerc0814 survey scan, 4 meshes traced on it, 12 sites, the local
  piece of each official sheet):
  - where our sheets lie on the official sheet, they are within a median 1.3 voxels (~12 µm), with no offset
    (signed median −0.01);
  - they cover 37 % of the official surface within 2 voxels and 54 % within 4;
  - the best-matching sheet stays on the official layer for ~38 % of its overlap and is on a neighbouring winding for
    the rest. Sheets drift between adjacent windings through places where windings touch.
  - Two fixes changed nothing (an ambiguity test on crossings; jump cuts on the raw crossings), so they are off.
  - For pretraining this means each pixel sits on a real papyrus surface: a median 66 % of a sheet's cells hold an
    accepted m7 crossing, the rest is interpolated. Global layer identity is not kept.
- **Orientation:** the normal's mean |cos| to the axis direction has a median of 0.83 per patch. 4 % of patches are
  below 0.2: there the "toward the axis" orientation is ambiguous, and the stack may be upside down relative to A's
  convention.

## 4. Pretraining (`train.py`, `mae.py`, `data.py`)

- **Crops:**
  - sampling: a volume (in proportion to its usable crops), then a patch (by usable crops), then a crop origin + a
    random offset in its 32-px cell, then 17 of 21 layers ±2 (A's depth jitter);
  - on the GPU: the official robust normalisation over the crop's sheet voxels, then A's training augmentation graph
    (`augment.py`, byte-identical to ink9um_train's). The sheet mask goes through the label slot, so it follows the
    spatial transforms.
- **Objective:** 60 % of the 16 × 16-pixel columns hidden through all 17 layers. The mask is applied again after the
  depth-fusion stem and every encoder stage. The loss is MSE on the hidden sheet pixels of the normalised, augmented
  input.
- **Optimiser** (configs/pretrain.json): AdamW 3e-4, betas 0.9 / 0.95, weight decay 0.05, batch 64 in micro-batches of
  32, bf16, gradient clip 1, compiled.
- **Schedule: warm-up / stable / decay.** A 2k warm-up, then a constant rate until a person decides to stop
  (`touch <run>/COOLDOWN`), then a 4k linear cool-down to 1 %. 60k steps is only the cap. A plateau (< 1 %
  improvement per 2,500-step window, twice) is logged as advice, never acted on.
- **Speed and memory:** 88 samples/s on an RTX 3090 with 12 data workers, data wait 0, 11 GB GPU peak. A micro-batch
  of 64 peaks at 21 GB.
- **How long (pt1):** the loss fell 0.75 → 0.49 by 10k and was flat from ~14k, while the gradient norms kept rising
  (median 4 by 17.9k). The cool-down started at 17,890 and ended at 21,890; it took the loss from 0.472 to 0.450.
  The only controlled 3-D length study (Wald et al. 2024) found a quarter of the best schedule within 1 Dice of it.

## 5. Fine-tuning and judging (done; docs/RESULTS.md)

- **Fine-tuning:** `ink256pt export` → `ink256pt finetune-data` → `ink256pt finetune`. This is A's all1 recipe, data
  and schedule, started from the export, for 30k steps.
- **Judged like A:** ink found at FPR 0.5 % on the sentinel's 8 items (`ink256pt evaluate`), then ink areas,
  single-checkpoint views and the automatic-label study.
- **The result, production pipeline C:** first of 371 pipelines on the sentinel, and level with A in ink area. It
  needs its own automatic-label thresholds.
- **Not done:** a leave-one-scroll-out test that mimics the prize situation (the held-out scroll's CT in pretraining,
  none of its labels in fine-tuning).

**Open question for the prize rules:** whether self-supervised pretraining on a prize scroll's own CT counts as
"training data" overlapping a claimed region. The rules do not say. Ask the organisers, or keep the claimed region
out of the sites (an exclusion zone).
