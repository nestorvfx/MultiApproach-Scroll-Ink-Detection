# Contact, flattening, voxel-size, oblique-sampling, ink-contrast and over-retrieval augmentation (2026-11-12)

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

Training augmentations that keep the labels true, in `src/ink9um_train/geom_aug.py`. They are off unless
`INK9UM_GEOM_AUG` is set (`train.py`), and this folder holds their verification.

- **Contact.** Real neighbouring windings are laid against the written face, and less often behind the sheet.
  On an unread scroll the next winding often presses on the written face. Contact is rare in the training corpus,
  and the stored models lose a third to two thirds of the ink they find there.
- **Scale** (round 6), three decoupled axes: the scan's voxel size (core: a 9.6 µm item read as an 8–12 µm scan;
  tail 6.2–14.8 µm), the writing's size in-plane, and the sheet's thickness in depth.
- **Flatten.** The distortions of a flattened mesh render:
  - in-plane: anisotropic scale and shear, a smooth elastic warp, stretch or compression bands, mirrored past the
    window's edge so nothing is smeared;
  - along depth: a smooth offset, a tilt and fibre-scale ripples.
- **Oblique sampling.** The mesh normal is not the sheet normal: layers are read along a direction tilted up to 25°
  (tail to 38°), pivoting on the written face, which stays registered.
- **The scan's resolution** (rounds 4 and 6): an over-retrieved phase reconstruction, H = 1 / (1 + b k²) in 3-D
  and a depth-only blur up to 2.2 layers.
- **Ink contrast** (round 4, insurance). The ink's contrast at the face (bright, dark or none by scroll and scan) scaled
  or reversed, the papyrus structure kept. The stored models turn out to be insensitive to it.
- **Quality field** (off by default). A smooth local gain / offset field; the stored models already ignore it.

All run on the GPU on the raw uint8 batch, before the curated graph (`augment.GpuAugment`). A share of the windows
(20 %) is left out of all of them, and strong draws (the axes' tails and contact) are capped at two per window
(round 6). Nothing is pre-rendered, so the full labelled corpus trains with them as it is.
In-plane rotation was already complete before this: any angle (p 0.5), 90° turns (p 0.5) and transposes (p 0.2) in the
curated graph.

## Which augmentations add information

An augmentation teaches something only where the model is not already invariant to it. The stored models' drop on an
augmented input measures that gap. Mean AUC over the seven held-out parts (`results/items_scores_mean.txt`):

| Augmented input | A | C | D | Verdict |
|---|---|---|---|---|
| None | 0.906 | 0.908 | 0.904 | |
| Contact, training draw (front) | 0.760 | 0.747 | 0.724 | the main gap |
| Voxel size: content 0.8× in 3-D | 0.844 | 0.868 | 0.847 | the second gap; the curated graph only enlarges |
| Voxel size: content 1.25× | 0.890 | 0.893 | 0.895 | small |
| Oblique sampling 25° + wander | 0.881 | 0.888 | 0.895 | small: the corpus's own meshes already vary |
| Oblique sampling 15° | 0.897 | 0.904 | 0.903 | almost none |
| Flatten, extended, training draw | 0.893 | 0.897 | 0.895 | small |
| Contact behind only | 0.889 | 0.904 | 0.882 | small |
| Quality field | 0.905 | 0.903 | 0.905 | none: switched off |
| Over-retrieval low-pass, b 4 (round 4) | 0.835 | 0.856 | 0.843 | a gap: p 0.3 |
| Ink's contrast reversed, structure kept (round 4) | 0.906 | 0.895 | 0.891 | none: kept at p 0.3 as insurance |
| Worst common stack: ink removed, contact, low-pass b 2 | 0.716 | 0.709 | 0.718 | the evidence survives stacking |

Every row keeps the models well above chance, so none destroys the ink signal. Contact, the smaller voxel size and the
over-retrieval low-pass are what the corpus lacks. Flatten, oblique sampling and the larger voxel size are cheap insurance for meshes and scans
unlike the corpus's.

Invariants for the new parts (`results/unit.json`):
- **T9 oblique sampling:** registration at the face layer 1.000; 6 layers out, 0.988 (slanted, as intended).
- **T10 quality field:** the stroke-to-fine-texture ratio after / before is 0.99–1.01, so signal and noise scale
  together.
- **T11 voxel size:** registration 0.998 at 0.75× and 0.999 at 1.33×; supervision kept.
- **T6 in-plane warp with mirroring:** registration 0.9995; supervision kept everywhere.

The whole default set (round 4: with the ink edit and the low-pass) adds 0.18 s per batch of 64 on this card (0.24 s
with the curated graph vs 0.06 s; peak 10.5 GB, before the forward pass). It runs in the trainer: D fine-tuned for 80
steps at batch 16 at 1.59 it/s vs 1.68 without, loss finite.

Not done, and why:
- **Rigid out-of-plane rotation.** A 15° rotation moves the sheet 34 layers out of the 17-layer window at the window's
  edge. The physical version is the sampling tilt above, which pivots on the face.
- **Weakened ink.** Labels would claim ink the image no longer shows. Contact weakens the ink cue the physical way.
- **Cut-and-paste of ink or windows.** Seams would carry the labels' outlines (a shortcut).

## Results (RTX PRO 4000 box, 2026-11-12)

The test material is seven labelled held-out parts of PHerc0139, PHerc0814, PHerc1667 and Paris 4. They come in fine
(9.6 µm) and survey (9.362 µm) scans: the sentinel's items in the depth-search archive. Each part was augmented whole,
the way training augments windows, and compared with the same part where its **real** next winding was moved in.
That reference collapses the air in thick renders (`gap_collapse_thick.py`): k025 leaves a quarter of the air, k000
none.

**1. Invariants (`verify_unit.py`, 64 real windows, `results/unit.json`): all pass.**

- **T1.** The recomputed normalisation constants equal the data workers' exactly: 64/64 originals, 64/64 augmented.
- **T2.** The written sheet stays exactly as it was up to its face: maximum change 0, face-band change 0.
  The donor raises the 1–4 layers beyond the face by +40 grey levels.
- **T3.** A donor placed far changes nothing before the window's own neighbour, and nothing at all where no neighbour
  is in the window.
- **T4.** Labels and supervision are unchanged, bit for bit.
- **T5.** The identity warp is the identity.
- **T6.** A warped window stays registered to its warped labels: 99.95 % agreement.
- **T7.** The depth warp leaves the labels and stays within the voxel range.
- **T8.** The whole step with the curated graph, on a batch of 64 × 17 × 256 × 256:
  - the output is finite;
  - it adds 0.16 s per batch on this card (contact 0.13, flatten 0.03), memory-bandwidth-bound elementwise work;
  - peak 5.2 GB.

  A 5090 or H100 has 2.5–5× the bandwidth, so the cost should be a few percent of D's step.

**2. The trainer itself.** D was fine-tuned for 80 steps at batch 16 through the iteration pipeline's
`ink9um_job.py`, with `hook_finetune.py`. The loss stayed finite and a checkpoint was written. Speed was 1.62 it/s
with the augmentation vs 1.68 without.

**3. The packing it produces, in the model's view (`verify_items.py calib --horizon 7`, `results/items_calibration_h7.txt`).**
Medians over the seven parts on their scored pixels:

| | Openness p25 / p50 / p75 | Front fill p50 | Contact share |
|---|---|---|---|
| Training items as they are | 0.79 / 0.92 / 0.96 | 0.33 | 6 % |
| **Augmented: the training draw** | 0.36 / 0.56 / 0.82 | 0.57 | 13 % |
| Augmented: several windings packed | 0.35 / 0.50 / 0.71 | 0.60 | 14 % |
| Reference: real neighbour moved in (k000) | 0.40 / 0.57 / 0.80 | 0.59 | 12 % |

**4. How the stored models react (`verify_items.py score`, `results/items_scores_mean.txt`).** Mean over the seven
parts: AUC, and the share of the labelled ink found at FPR 0.5 %.

| | A | C | D |
|---|---|---|---|
| As is | 0.906 / 0.34 | 0.908 / 0.38 | 0.904 / 0.36 |
| Reference: real neighbour, ¼ of the air left (k025) | 0.845 / 0.21 | 0.877 / 0.30 | 0.835 / 0.29 |
| Reference: real neighbour, no air (k000) | 0.776 / 0.16 | 0.790 / 0.20 | 0.783 / 0.24 |
| **Augmented: the training draw (front)** | 0.760 / 0.18 | 0.747 / 0.16 | 0.724 / 0.15 |
| Augmented: several windings packed | 0.749 / 0.16 | 0.750 / 0.13 | 0.690 / 0.11 |
| Augmented: contact behind only | 0.889 / 0.34 | 0.904 / 0.34 | 0.882 / 0.34 |
| Augmented: flatten (extended: voxel size not included, ripple, mirroring) | 0.893 / 0.29 | 0.897 / 0.33 | 0.895 / 0.33 |

What the table shows:
- The training draw puts the models where the real moved-in neighbour does, a little harder. The reason is in
  `verify_items.py donor`: here the donor is the same part turned 180°, so it carries dense text on its recto. Its
  recto lands about one sheet (median 4.4 layers) beyond the written face, inside the ±8-layer view. The stored models
  partly read that ink as their own: on front composites their maps follow the donor's labels (AUC 0.55–0.63 vs ~0.45
  as is). Behind the sheet they do not.
- That is a real failure mode in compact scrolls, where consecutive windings carry text. The labels (own ink only)
  teach the model to avoid it.
- Flatten costs the stored models little, and the image stays registered to the labels; misregistration would have
  collapsed the AUC.

**5. By eye (`results/contact_xsec.png`, `results/flatten_views.png`; made by `verify_render.py`, not committed because
the repository ignores `*.png`).**
- Contact: papyrus against the written sheet with a thin seam, as in the real-neighbour reference.
- Flatten: the ink outline follows the cracked ink region through the warp, the checkerboard shows a smooth fold-free
  map, and the depth warp shifts and tilts the sheet.

**What this does not show.** These are stored models that never saw contact. Whether a model trained with it reads
ink under contact can only be shown by training: "Using it: the training run", below.

## What else drops the score: scan and ink physics (2026-11-12, round 3)

The question: which realistic difference between sheets, scans or scrolls takes a model from ~0.9 toward 0.6–0.7 while
the ink is still there? An ideation agent proposed candidates from the CT-physics and papyrus literature (no
community sources); every one was tested here, inference-only, on the seven labelled held-out parts.

**The battery** (`verify_scenarios.py`, `results/scenarios.txt`). AUC A / C / D, mean over the parts; the worst part's
AUC in brackets:

| Perturbation (labels unchanged) | AUC | Worst |
|---|---|---|
| None | 0.906 / 0.908 / 0.904 | (0.80) |
| Ink's stroke-scale residual removed (per-layer edit; round 4: it also removes the papyrus structure inside the strokes) | 0.761 / 0.805 / 0.822 | (0.60) |
| Ink's stroke-scale residual halved (same edit) | 0.803 / 0.820 / 0.849 | (0.57) |
| Same edits on labels shifted 64 px (sham) | 0.88–0.91 | (0.77) |
| Sheet split into its fibre layers, 2-layer air gap | 0.776 / 0.765 / 0.761 | (0.64) |
| Broader point spread (Gaussian σ 2 px, 1.5 layers) | 0.777 / 0.801 / 0.819 | (0.63) |
| Over-retrieved phase: H = 1 / (1 + 8 k²) | 0.799 / 0.807 / 0.816 | (0.65) |
| Ink contrast sign flipped in the face band (per-pixel mirror about the layer's no-ink mean: same caveat) | 0.845 / 0.931 / 0.842 | (0.63) |
| Noise ×3; under-retrieved halos (a = 2, 4); edge fringes | 0.89–0.91 | (0.73) |
| 8-bit window clipping at the 95th / 85th percentile; floor at the 30th; 16 grey levels | 0.89–0.91 | (0.79) |
| Smooth depth offset field ±4 layers | 0.900–0.903 | (0.81) |

**A cross-scan gap on identical papyrus** (`cross_scan/`, `results/cross_scan.txt`). Paris 4 w02 was scanned at
ESRF (fine, pooled to 9.6 µm) and at Diamond (7.91 µm, 53 keV), with registered labels. Label shifts up to 6 px cost
nothing, and the Diamond labels score best unshifted.

> **Correction (round 5).** The Diamond row below was scored on the wrong pixels. `cross_scan/dls_job.py` marked a
> column valid only if all 31 layers were > 0, and the Diamond render stores its air as 0. So inference and scoring
> covered only the 11 % of its supervision with no air within ±15 layers: the most packed papyrus. Scored as the
> sentinel scores (the centre layer has data), the Diamond reads **0.950 / 0.922 / 0.974** (A / C / D; that subset
> 0.805 / 0.776 / 0.878, the rest 0.962 / 0.935 / 0.982). The large "cross-scan gap" was contact, measured on one scan
> only. Round 5, part A has the details.

| Paris 4 w02 (AUC / ink found at FPR 0.5 %) | A | C | D |
|---|---|---|---|
| ESRF fine scan | 0.980 / 0.55 | 0.982 / 0.61 | 0.986 / 0.68 |
| **Diamond scan** | **0.805 / 0.14** | **0.776 / 0.06** | **0.878 / 0.18** |
| fine, ink stroke-scale residual reversed (g −1; the per-layer edit, withdrawn) | 0.773 / 0.09 | 0.855 / 0.12 | 0.821 / 0.09 |
| **fine, the ink's contrast reversed, structure kept (round 4, g −1)** | **0.980 / 0.52** | **0.982 / 0.62** | **0.987 / 0.69** |
| fine, the ink's contrast removed, structure kept (round 4, g 0) | 0.981 / 0.54 | 0.982 / 0.62 | 0.987 / 0.68 |
| fine, reversed, structure kept, + over-retrieval b 8 (round 4) | 0.954 / 0.47 | 0.953 / 0.45 | 0.958 / 0.55 |
| fine, residual reversed at half strength + over-retrieval b 8 (withdrawn edit) | 0.850 / 0.11 | 0.798 / 0.10 | 0.661 / 0.03 |
| fine, residual weakened (g 0.3), same sign (withdrawn edit) | 0.945 / 0.51 | 0.965 / 0.54 | 0.976 / 0.61 |
| fine, over-retrieval b 16 (the Diamond's gap visibility) | 0.894 / 0.47 | 0.912 / 0.38 | 0.960 / 0.55 |
| fine, under-retrieval a 4 | 0.968 / 0.54 | 0.973 / 0.59 | 0.980 / 0.65 |

In the Diamond scan the ink reads darker at the face; in the fine scan it reads brighter. Round 3 read the reversal
rows as reproducing the Diamond gap; round 4 showed that edit destroyed the in-stroke structure, and the ink's
contrast reversed with the structure kept costs nothing. None of the perturbations tested reproduces the gap.

**The ink's contrast sign differs by scroll and by scan** (`cross_scan/inksign.py`). Mean ink-minus-papyrus contrast
in the face band, in noise units:

| Item | Ink at the face |
|---|---|
| Paris 4 w02 (fine scan) | bright, +0.9 to +1.0 |
| PHerc1667 | bright, +1.9 |
| PHerc0139 (fine and survey scans) | dark, −0.9 to −1.0 |
| PHerc0814 | weak or mixed, +0.2 / −0.3 |
| Paris 4 w02 (Diamond scan) | dark, ≈ −0.5 |

**Conclusion as written in round 3, withdrawn in round 4.** Round 3 concluded that the ink's density contrast (bright,
dark or absent by scroll and scan) was the largest realistic gap after contact, and that reversing it reproduced the
Diamond gap. Both rested on the `inklf` / `inkneg` edit, which scaled a per-layer residual against the layer's no-ink
mean. Rendered (round 4), that edit wipes out the papyrus's own structure inside the strokes and cuts label-shaped
holes through the sheet where it undulates. With an edit that changes only the ink's contrast and keeps the
structure, the stored models read the ink as well reversed or removed (round 4). What the round-3 rows do show: the
models read the ink from the texture inside the strokes; destroy it and they lose 0.1–0.2 AUC.

The sign measurements above are direct and stand. The Diamond gap itself was mostly a scoring artefact (correction
above; round 5).

**Round 3's recommendations and what became of them (round 4):**
1. Ink-contrast augmentation: implemented with an edit that keeps the papyrus structure; the stored models turn out
   to be insensitive to it, so it is kept at p 0.3 as insurance, not as a measured gap.
2. Over-retrieval low-pass: implemented as recommended, p 0.3, b log-U(0.5, 8).
3. "The Diamond renders excluded for low ink visibility": wrong. prod1 excluded them, but the all1 data that A–D trained
   on includes them (Paris 4 w01, w03, w05, w06 and, after a re-check, w07). 11 Diamond renders train; only Paris 4
   w02 is held out, as the sentinel's cross-scan test. Nothing to add.
4. Lamina split: not implemented (low priority).

## Round 4: the ink's contrast, the over-retrieval, and how much of each (2026-11-12)

### The ink-contrast edit: three versions, and what the renders showed

The aim was to scale the ink's contrast at the face by g (fainter, none, reversed) and leave everything else alone.
Each version passed its unit checks (identity at g 1, sign reversed, nothing changed outside the ink and the band,
labels and constants intact); only the renders (`verify_render.py --only ink`: the written face read at its own depth,
and depth cross-sections) told them apart.

| Version | What it scaled | What the render showed | Stored models, reversed (A / C / D) |
|---|---|---|---|
| 1 (round 3's `inklf`, first `geom_aug`) | per layer, the Gaussian-2.5-px part of (voxel − the layer's no-ink mean) | at g 0 and −1 the strokes became flat black or white blobs; the cross-sections show label-shaped holes cut through the sheet (changes > 10 noise units). Where the sheet undulates, ink and no-ink pixels sit at different depths, so the "residual" is the sheet's relief and air | 0.789 / 0.813 / 0.826 |
| 2 | the same, at the same depth from a per-pixel face map, local means | better, but where the sheet zigzags faster than the face map follows, the local estimate is placement error; on stroke-shaped non-ink papyrus the same estimate gave 2–4 noise units (it should be ~0) | not scored |
| **3 (kept)** | the window's ink-minus-papyrus **profile**: per depth offset from the written face (−3…+3), the mean over the supervised ink minus the mean over a no-ink ring 3–24 px from it; (g − 1)·profile added under the ink's soft mask | the papyrus structure inside the strokes is untouched at every g; the change is a thin layer that follows the face (`results/ink_faces.png`, `ink_xsec.png`) | **0.906 / 0.895 / 0.891** |

Averaged over a window, the face map's local misplacement cancels and the ink's systematic signal stays: the thin
dense layer and its relief. This is the quantity `cross_scan/inksign.py` measured per scroll. Examples, in noise units at
offsets −3…+3: Paris 4 (fine) −0.1 −0.3 +0.2 **+1.8 +2.7 +2.2** +1.8, bright in front of the face; PHerc0139 +3.9 +3.5 +3.7
+1.9 **−3.5 −7.8 −8.5**, a denser, sharper surface with less in front; PHerc0814 weak. The decoys of version 1 (the same
edit on stroke-shaped non-ink papyrus) are gone: with version 3 they would paint ink-like contrast under a no-ink label.
In front of the face, bright ink over air cannot be reversed below the air level, so the smoothed level is floored at
air and the voxel's noise stays on top (a hard per-voxel floor flattened 9 % of the changed voxels, noise-free: a cue).

Invariants (`verify_unit.py` T12, 64 real windows): identity at g 1 exactly; at g −1 the sign of the ink's excess
reverses in 98 % of the windows inside the sheet and at the face and in 94 % in front of it (median after / before
−0.61 and −0.47: the sub-voxel face resampling smooths the change in depth, and the air floor withholds 8 %); the texture
inside the strokes kept (high-pass after / before 0.965–1.001, p5–p95); nothing changes beyond the ink's reach or the
band; labels and normalisation constants exact. Tests: `test_ink_contrast_*` (CPU), among them a sheet whose face steps
by 3 layers under unlabelled papyrus: no change (version 1 read the step as ink).

### What the corrected edit shows: the stored models do not read the ink's sign

Whole held-out parts edited per 256-px tile, as training edits windows (`verify_items.py`), AUC A / C / D:

| | A | C | D |
|---|---|---|---|
| As is | 0.906 | 0.908 | 0.904 |
| Ink reversed (g −1) | 0.906 | 0.895 | 0.891 |
| Ink removed (g 0) | 0.909 | 0.903 | 0.897 |
| Ink halved (g 0.5) | 0.907 | 0.906 | 0.901 |

And on Paris 4 w02's fine scan, reversed: 0.980 / 0.982 / 0.987, as is 0.980 / 0.982 / 0.986; reversed and
over-retrieved (b 8): 0.954 / 0.953 / 0.958 (`cross_scan/w02_inkprof.py`). So:
- **Round 3's ink rows and its Diamond "reproduction" were the edit's damage**: version 1 destroyed the structure inside
  the strokes, which is what the models read. That finding stands in its own right: the texture inside the strokes is
  the evidence.
- **The Diamond gap of the same papyrus** (0.805 / 0.776 / 0.878 as round 3 measured it) turned out in round 5 to be
  a scoring artefact: those pixels were the render's most packed 11 %. Scored as the sentinel scores it is 0.950 /
  0.922 / 0.974, and a forward model of measured small differences reproduces that.
- **The ink edit is kept, at p 0.3, as insurance**: the sign does differ between scans, and contact and the low-pass
  degrade the texture the models read, so a model trained with them could start leaning on the sign. It is cheap
  (0.07 s per batch of 64 here) and keeps the labels true; `{"ink": null}` drops it.

### The over-retrieval low-pass

`lowpass_3d`: H(k) = 1 / (1 + b k²) in 3-D (k in rad / voxel), b log-U(0.5, 8), p 0.3, on whole windows (mirrored
padding, 32 px / 8 layers). b 4 costs the stored models 0.835 / 0.856 / 0.843 (from 0.906 / 0.908 / 0.904) although the
curated graph already blurs (Gaussian σ 0.3–1.5, p 0.3) and simulates low resolution: the heavy-tailed shape is new to
them.
T13: identity as b → 0 (max change 0.0009); fine detail kept 0.30 at b 2 and 0.16 at b 8.

### How much of each, and how far past reality

(Round 6 widened the scale, resolution and tilt axes, lowered the in-plane and depth warps, and capped strong draws;
the shares as they now are: "Round 6", below.)

The run's goal is the most general reader, so each nuisance the physics says can vary is randomised over a range at
least as wide as the corpus and the target show (domain randomisation), while the evidence itself (the ink's physical
presence and its registration to the labels) is never touched.

| Section | Share of windows | Why this much |
|---|---|---|
| none (clean) | 20 % (+ ~2 % no section drawn) | the natural distribution as an anchor; D's encoder uses batch norm, whose running statistics should stay near real data |
| contact in front / behind | 50 % / 20 % | the corpus has contact on 2–6 % of its area, an unread scroll's packed sheets far more. The main gap (0.72–0.76) |
| flatten: in-plane / depth / voxel size | 50 % / 40 % / 40 % | mild each (0.89–0.90), voxel size 0.8× a real gap (0.84–0.87) |
| oblique sampling | 25 % | small gap; the corpus's meshes already vary |
| over-retrieval low-pass | 30 % | a real gap (0.84–0.86) |
| ink contrast | 30 % | insurance (above); g: 30 % same sign 0.25–1.5×, 30 % about none, 40 % reversed −0.3…−1.2, ±30 % across the window |
| quality field | 0 | no gap (0.903–0.905) |

All draws are independent, so a non-clean window gets 2.9 sections on average, 1.2 of them strong (contact, low-pass,
the ink's sign about none or reversed). The worst stack that occurs in a few % of windows, ink removed then contact
then low-pass b 2, still reads at AUC 0.716 / 0.709 / 0.718 (A / C / D) with the stored models: the evidence survives stacking. The
trainer logs the counts every 2,000 batches; on 1,280 windows of the smoke: clean 21 %, front 42 % (53 % of the rest).

Wider than reality, on purpose: voxel size 0.75–1.33× (the corpus spans 7.91–9.6 µm), the ink's contrast up to 1.5×
and reversed to −1.2×, over-retrieval to b 8, fused contact (gap −0.5). Not done, because they would teach something
false or a shortcut:
- whole-window intensity inversion: air would be brighter than papyrus, which no scan shows;
- depth flips: the recto's direction is a convention the pipeline keeps and checks (forward vs reversed readings);
- painted or pasted ink, decoys under no-ink labels: label-shaped artefacts or ink-like contrast labelled no-ink;
- weakening the ink's texture: the labels would claim ink the image no longer shows (version 1's lesson);
- the lamina split (round 3's item 4): left out at your request.

## Round 5: stress tests, inference only (2026-11-12). Nothing here is in the training run

The question: if the ink is still there, what takes the stored models from ~0.9 to 0.6–0.7? Is it a single nuisance
pushed past the training range, or several moderate ones together? And is the Diamond gap of the same papyrus one of
them? Each test was read by A, C and D as stored, on the seven held-out parts (`stress/stress_items.py`,
`results/stress_items.txt`) or on Paris 4 w02 (`stress/diamond_forward.py`, `results/diamond_forward.txt`). "Lost" is
the share of the AUC above chance that a perturbation removes, mean of the three models (base 0.906 / 0.908 / 0.904).

### Each axis pushed past its training range

| Axis | Training | Pushed to | Lost | AUC A / C / D |
|---|---|---|---|---|
| Voxel size, 3-D | 0.75–1.33× | 0.7× / 0.6× / 1.5× | **19 % / 35 % / 21 %** | 0.84 / 0.82 / 0.82; 0.77 / 0.79 / 0.74; 0.82 / 0.82 / 0.82 (D's worst part 0.47) |
| Sheet thickness (depth only) | 0.8–1.25× | 0.6× / 1.6× | **15 %** / 9 % | 0.86 / 0.88 / 0.81; 0.88 / 0.88 / 0.86 |
| In-plane scale only | none (curated ≤ 1.18×) | 0.7× / 1.4× | **14 %** / 4 % | 0.85 / 0.85 / 0.84; 0.89 / 0.89 / 0.89 |
| One axis squeezed | 0.8–1.25× | 0.6× | **16 %** | 0.84 / 0.85 / 0.84 |
| Depth blur only | curated σ ≤ 1.5 per axis | σ 2 layers | **20 %** | 0.83 / 0.82 / 0.83 |
| In-plane blur only | curated σ ≤ 1.5 | σ 1.5 px | 10 % | 0.85 / 0.86 / 0.88 |
| Oblique sampling | ≤ 25° + wander | 40° | 8 % | 0.87 / 0.87 / 0.88 |
| White noise | curated | 5× the scan's | 8 % | 0.87 / 0.87 / 0.89 |
| Mesh off the face | depth warps | ±3 layers, constant | 4–6 % | 0.86–0.91 |
| Mesh noise | ripple ≤ 0.75 layers | 1.5 layers at 8 px; 3 at 32 px | 5–6 % | 0.87–0.90 |
| Shear | 0.15 | 0.4 | 4 % | 0.89 / 0.90 / 0.88 |
| Elastic | ≤ 0.1 of its length | the folding limit (3.3–3.9 px over 40 px; 3× the training maximum folds the map) | 2.5 % | 0.90 / 0.90 / 0.89 |
| Intensity transfer | curated gamma 0.7–1.5 | gamma 0.4 / 2.5; equalisation; a random monotone curve | 0–6 % | 0.87–0.91 |
| Structure only | – | local contrast normalisation (16 px), per layer / 3-D | 9 % / 3 % (D 0 %) | 0.85 / 0.86 / 0.91; 0.88 / 0.89 / 0.91 |
| Correlated noise; edge enhancement (a 16) | – | 3×; capped 4× | 2 %; 6 % | 0.88–0.91 |

The cliffs are geometric: the voxel size on both sides, the sheet's thickness, the in-plane scale, and the depth blur.
The current ranges stop where they begin. Intensity, contrast and structure-only inputs are not a lever: the robust
normalisation and the texture inside the strokes carry the reading.

### Several moderate nuisances together: the drastic drop

| Combination (applied in the physics' order) | Lost | AUC A / C / D (worst part) |
|---|---|---|
| **mild**: voxel 0.87×, depth 0.9×, oblique 12°, low-pass b 1.5, blur 0.7 px, gamma 1.25, noise 1.5× | **35 %** | 0.75 / 0.77 / 0.78 (0.53 / 0.49 / 0.67) |
| **edge** of the training ranges: voxel 0.75×, depth 0.8×, oblique 25°, low-pass b 8, blur 1 px, gamma 1.5 | **74 %** | 0.60 / 0.55 / 0.67 (0.48 / 0.30 / 0.48) |
| contact (the training draw) + mild | 74 % | 0.62 / 0.59 / 0.61 |
| contact + edge | 95 % | 0.49 / 0.49 / 0.58: chance |
| contact + voxel 0.8× | 54 % | 0.71 / 0.71 / 0.64 |

Each ingredient of "mild" costs a few percent alone. Measured at stronger settings: voxel 0.8× 13 %, oblique 15° 1 %,
low-pass b 4 15 %, blur 1.5 px 10 %, gamma and noise ~0 (39 % summed even at those strengths); at mild's weaker settings
the sum is an estimated 15–20 %, against 35 % together. Moderate nuisances compound
more than additively; scale and resolution multiply (a smaller sheet under the same blur loses relatively more).
This is the drop that was missing: no single realistic nuisance does it, the realistic combination does. The training
draws are independent (2.9 sections per non-clean window), so the trained model will see such combinations; the
stored models never did. These are the stored models' numbers, not a forecast for the trained one.

### Part A: the Diamond gap was the scoring mask plus contact

The round-3 cross-scan job scored the Diamond render only where all 31 layers are > 0, and that render stores air as
0. So it scored the 11 % of the supervision with no air within ±15 layers. Scored as the sentinel scores (the centre
layer has data), on Paris 4 w02, A / C / D:

| | AUC | ink found at FPR 0.5 % |
|---|---|---|
| ESRF fine scan | 0.980 / 0.982 / 0.986 | 0.55 / 0.61 / 0.68 |
| **Diamond scan** | **0.950 / 0.922 / 0.974** | **0.55 / 0.51 / 0.61** |
| Diamond: the old mask's 11 % (no air within ±15 layers) | 0.805 / 0.776 / 0.878 | |
| Diamond: the other 89 % | 0.962 / 0.935 / 0.982 | |
| Diamond: no air in the 8 layers in front / air there | 0.923 / 0.877 / 0.953; 0.961 / 0.940 / 0.983 | |
| fine → 7.91 µm (content 1.21×) | 0.973 / 0.972 / 0.984 | 0.60 / 0.55 / 0.64 |
| 7.91 µm + the face placed as the Diamond's (1.3 layers further in front of the mesh) | 0.968 / 0.965 / 0.971 | |
| 7.91 µm + the measured transfer (amplitude 1.2× at 0.1–0.25, 2.8× at 0.45 cycles / px: the Diamond is grainier, not softer) and its depth edge (2.5 vs 2.0 layers) | 0.973 / 0.969 / 0.981 | |
| 7.91 µm + the Diamond's histogram | 0.968 / 0.965 / 0.968 | |
| **all four together** | **0.955 / 0.952 / 0.958** | **0.54 / 0.56 / 0.61** |
| all four + the masked air (darkest 12.7 % set to 0) | 0.951 / 0.947 / 0.957 | |
| all four + the ink's contrast at the Diamond's sign | 0.951 / 0.947 / 0.958 | |
| all four + white noise to the Diamond's high-frequency power | no change (the transfer already matches it) | |
| Diamond → 9.6 µm (the reverse) | 0.930 / 0.949 / 0.976 | |

The Diamond scan of this papyrus costs the models 0.01–0.06 AUC, not 0.1–0.2. Four measured, individually small
differences together reproduce that for A and D, and C half-way; the noise and the ink's sign add nothing. The large
number round 3 reported came from the most packed papyrus alone.

### What this suggests for the training run (not applied; for decision)

- **Widen and decouple the scale axes.** Voxel size in 3-D 0.6–1.6×, the sheet's thickness alone 0.6–1.6×, the
  in-plane scale alone 0.7–1.4×. Stroke widths and sheet thicknesses differ between scribes and papyri at least this
  much, and the scan pitch adds ±10 % (7.9–9.6 µm). These are the steepest cliffs found, and the current ranges stop at
  their edge.
- **A depth-only blur up to σ 2 layers**: the curated graph's blur draws σ 0.3–1.5 per axis, and depth blur alone is
  the steepest resolution cliff (a scan whose depth resolution is worse than its in-plane one).
- **Oblique sampling to 35–40°** (8 % at 40°).
- **Leave intensity, shear and elastic as they are**: no gap.
- **Compounding**: the draws already combine; the open question is the far tail. At "edge + contact" the stored
  models are at chance, and nobody can tell from them whether the evidence is still there. Today three of these
  coincide in ~1 % of windows and all four in ~0.02 % (scale beyond 0.8 / 1.25×, low-pass b > 4, contact in front,
  curated blur σ > 1). If the scale axes are widened, that tail grows; a cap of two at a time would keep it from
  becoming label noise.

## Round 6: scale, resolution and tilt widened; strong draws capped (2026-11-12)

What round 5 found the models fall off, now in the training draw, each to a little past where its cliff starts, and
the compounding kept in check. In `geom_aug.DEFAULT`.

### What changed

| Axis | Stands for | Windows (of the non-clean) | Core | Tail (a strong draw) |
|---|---|---|---|---|
| Voxel size, 3-D | the scan's voxel size | 40 % | 0.8–1.25×: a 9.6 µm item read as a 7.7–12 µm scan | 0.65–1.55× (6.2–14.8 µm), 30 % of those |
| In-plane scale alone | the writing's and fibres' size (scribe, pen, papyrus) | 25 % | 0.87–1.15× | 0.7–1.42×, 40 % |
| Thickness alone | the sheet's thickness (papyrus quality, layers, compression) | 30 % | 0.8–1.25× | 0.62–1.6×, 35 % |
| Depth-only blur | a depth resolution worse than the in-plane one (wobbling normals, layer interpolation, anisotropic reconstructions); the noise put back to its measured level | 20 % | σ 0.5–1.2 layers | 1.2–2.2, 35 % |
| Oblique sampling | the mesh normal off the sheet normal | 30 % (was 25 %) | 0–25° | 25–38° (+ wander, ≤ 40°), 30 % |
| Over-retrieval low-pass | unchanged marginal (b log-U 0.5–8), split | 30 % | b 0.5–3 | b 3–8, 35 % |
| In-plane warp / depth warp | no gap found past the range (round 5) | 35 % / 35 % (were 50 / 40 %) | as before | – |
| Contact in front | the main gap | 50 % | | always counts as strong |

- **The scales are decoupled and resampled once.** The voxel size scales all three axes; the writing and the
  thickness each scale one. The products stay within 0.6–1.6×.
- **Past the window's edges a zoom-out shows mirrored papyrus.** In-plane, that ring is not supervised (it is 58 % of
  the window at 0.65×), so the loss only comes from real papyrus; over the mix that keeps 94 % of the supervised
  pixels. In depth (the 17-layer window lacks the layers a
  thinner sheet needs: 5 per side at 0.62×) the mirror keeps texture and noise. The first version repeated the end
  layer, which drew streaks constant in depth across a third of the window (seen in the first render of
  `results/scale_xsec.png`).
- **The cap** (`all.max_strong` 2): every window's strong draws are decided at once (`GeomAugment.make_plan`); where
  more than two fall, contact stays and the rest are kept at random; the others draw from their cores.

### Why these ranges

- **Voxel size.** The models read an item at its own pitch, so content scale s shows a pitch-p item as a scan at p / s.
  The corpus spans 7.91 (Diamond), 8.64 (coarse), 9.36 (survey) and 9.6 µm (fine), so the coarse side (10–12 µm)
  exists only through this axis. The core makes a 9.6 µm item an 8–12 µm scan; the tail reaches 6.2–14.8 µm so the
  target band sits well inside the trained range. Drawn on a 7.91 µm item the same factors reach 5.1 µm; that is ~1 %
  of windows, and the window carries no pitch to make the draw pitch-aware.
- **Object size is not the voxel size.** Letter and stroke sizes, fibre widths and sheet thicknesses differ between
  scribes and papyri independently of the scan, and independently of each other; hence two more axes, in-plane alone
  and depth alone, with their own tails.
- **How far.** Each tail goes a little past where round 5 measured the cliff starting (voxel 0.7× −19 %, 1.5× −21 %;
  thickness 0.6× −15 %; in-plane 0.7× −14 %; depth blur σ 2 −20 %; oblique 40° −8 %), so the band that matters gets
  most of the draws and the edge is still seen.
- **Why the cap.** Mild settings compound (35 % at in-range strengths, round 5), and edges with contact leave the stored
  models at chance, where the evidence may be gone and a label would be noise. Two strong draws per window keeps
  every hard case the physics allows (contact plus one far setting: contact + voxel 0.8× read at 0.64–0.71) while
  dropping the stacks nobody can show are still readable.

### The mix this gives (simulated, 200,000 windows, the module's own plan and draws)

| | Share |
|---|---|
| Natural (clean, or nothing drawn) | 21 % |
| Sections per non-clean window | 3.4 on average |
| Strong draws per non-clean window: none / one / two | 27 % / 45 % / 29 % (capped: 5 % of windows) |
| Windows at another voxel size | 32 %: 67 % of them read a 9.6 µm item as 8–12 µm, 89 % as 7–14 µm |
| Pitch a 9.6 µm item is read at, all windows, p5 / p50 / p95 | 7.8 / 9.6 / 11.8 µm |
| Total in-plane scale < 0.8 / 0.8–1.25 / > 1.25 | 6 % / 88 % / 6 % |
| Total depth scale < 0.8 / 0.8–1.25 / > 1.25 | 8 % / 85 % / 8 % |
| Strong, of all windows: contact / voxel / in-plane / thickness / low-pass / depth blur / oblique | 40 / 9 / 7 / 8 / 7 / 5 / 6 % |

### Verification

- **Tests** (`tests/test_geom_aug.py`, 80 of the suite pass): the voxel size at 0.65× and 1.55× keeps the labels
  registered, and a zoom-out's mirrored ring is unsupervised; thickness and in-plane scale are decoupled (the sheet
  thicker, the labels untouched; the writing larger, the sheet the same); a depth zoom-out mirrors, its end layers are
  not one layer repeated; tiered draws stay in their ranges; the cap holds with contact kept; the depth blur keeps the
  noise and blurs only along depth.
- **Unit checks** (`results/unit.json`, 64 real windows): registration at every axis's extreme 0.999–1.000, the
  supervision kept at 0.65× / 0.7× in-plane 0.42 / 0.49 (= s², the mirrored ring); thickness alone leaves the labels
  bit-identical and changes the depth gradient ×1.30 at 0.62× and ×0.60 at 1.6× (~1/s; finer than a layer averages
  out); the depth blur: noise sd 3.15 / 2.10 / 3.15 (before, blurred, restored), depth steps ×0.38; windows by strong
  draws 0 / 1 / 2 / 3+: 269 / 226 / 145 / 0 of 640, capped 5.5 %; constants exact; the whole step 0.27 s per batch of
  64 here (curated graph alone 0.06 s), peak 11.4 GB.
- **By eye** (`verify_render.py --only scale`: `results/scale_xsec.png`, `scale_faces.png`): each axis at its tail end,
  the warped ink outlines on the faces.
- **The trainer:** D fine-tuned 80 steps with every section on: 1.58 it/s (1.68 without), loss finite, no window with
  three strong draws.
- **Found and fixed on the way:** the depth blur first put back noise as if it were white; the scans' noise is
  correlated, so that over-restored it (sd 3.15 → 4.19). It now adds exactly what the blur removed, measured with the
  same estimator.

What this cannot show: whether training on these closes the gaps. The stored models' losses here are why they are in;
the run's sentinel measures what training does with them.

## Why contact (the evidence that motivated it)

- **Labelled sheets of other scrolls, same scans.** Moving the real next winding in drops AUC from 0.90–0.91 to
  0.78–0.79.

## How the contact composite is built (geom_aug.contact_front)

Per window, with a donor from another window of the batch (paired by noise level, turned or flipped in-plane, its
intensities mapped onto the window's air and papyrus levels):

1. **Geometry, at half resolution.**
   - The written sheet's body is the brightest layer near the centre.
   - Its face is the half-fall from the body to the darkest layer in front, at sub-layer precision.
   - Openness is the depth of that dip, and the window's own next winding is the first re-rise.
   - The donor's back face (verso) is found the same way on the depth-flipped donor. Its detected thickness is
     2.8–9 layers (median 4.4); under 2 layers in 0.1 % of columns, so the orientation is right.
2. **Placement.** The donor's verso is placed at `face + g(y, x)`.
   - Both surfaces are smoothed at 10 px, so the donor follows the written sheet at sheet scale, not at stroke scale.
   - `g` is a smooth field from −0.5 (the half-levels overlap: a fused seam) up to U(1, 3) layers, with a power draw
     U(0.8, 3) that sets how much of the window is in contact.
   - Inside a coverage patch (35–100 % of the window) the donor comes in to `g`. Outside it, the donor stays where the
     window's own neighbour was, so it peels away continuously and never lands closer than that neighbour.
   - With p 0.5 the donor is first packed the same way against a second donor, so several windings are in contact.
3. **Composite, as CT shows two sheets side by side.**
   - The written sheet is the original exactly, from its body to where it first falls below 30 % of the way from air
     to papyrus (per pixel, full resolution). This includes a faint ink layer on the face.
   - In the seam, the two sheets' blurred edges add above air (partial volume), capped at the papyrus level. Only the
     donor's rising edge enters the seam.
   - Beyond the seam the donor replaces whatever was there.
   - With p 0.5 the seam gets a thin depth blur (σ 1 layer) with the noise restored.
4. **Behind** (p 0.2): the same composite on the depth-flipped stacks. The donor's recto, possibly inked, then meets
   the written verso, as the outer winding does in a scroll, where every winding's ink faces the axis.
5. **Labels.** They do not change, and contact is drawn independently of them. p 0.5 of the windows get contact in
   front, so half the batch stays as the corpus is.

**What the verification changed.** Each step is in this folder's history; stored-model AUC on the strongest contact,
A / C / D, against the reference's 0.78 / 0.79 / 0.78:

| Version | AUC A / C / D | Problem found |
|---|---|---|
| Maximum of original and donor over the face, donor 0.8 layers into it | 0.59 / 0.58 / 0.58 | The face band brightened by +17 grey levels: the ink contrast was washed out, which would teach the model to report ink the image no longer shows |
| Partial-volume seam, donor following the face at 3 px | 0.66 / 0.65 / 0.64 | The donor copied the ink's own relief on the face and cancelled it |
| Following at 10 px, the repo's laminarity scale | ≈ 0.72 / 0.70 / 0.72 | Remaining gap to the reference explained by the donor's own dense ink |

Protecting the written sheet to its 30 % fall-off instead of its 50 % face changed little; it is kept because it
matches the reference's rule of moving only air.

## How flatten is built (geom_aug.scale3d_grid, inplane_grid, depth_positions)

**Voxel size**, p 0.4: content scale log-U(0.75, 1.33) about the window's centre, in-plane and in depth together. It is
mirrored past the window's in-plane edge, with the labels, and replicated past its depth ends, because a mirrored
sheet would face the wrong way.

**In-plane**, p 0.5 of the windows, Jacobian kept above 0.3 so nothing folds over:
- per-axis scale log-U(0.8, 1.25) (p 0.5);
- shear ±0.15 (p 0.5);
- an elastic field (p 0.7): correlation length 20–80 px, amplitude up to 10 % of it;
- a stretch or compression band (p 0.25): 6–24 px wide, local scale 1 ± 0.6 at its centre, as where a mesh strip was
  strained or squeezed.

The image is sampled bilinearly, labels by nearest. Past the window's edge both are mirrored, so nothing is smeared and
the supervision stays. Windows partly outside their volume are not warped.

**Depth**, p 0.4:
- a smooth offset field up to ±1.5 layers (correlation 32–128 px);
- a tilt up to 1.5 layers across the window;
- a depth scale 0.8–1.25 about the centre (D's best reading used a depth ×1.25 view, a sign the old 0.87–1.15 range
  was narrow);
- with p 0.3, fibre-scale ripples (wavelength 16–64 px, up to 0.75 layers): the sheet's corrugation that the mesh does
  not follow.

This is a mesh that drifts off the face. The 2-D labels stay.

## How oblique sampling is built (geom_aug.oblique_grid)

p 0.25. A tilt U(0, 25°) in a random direction, plus a smooth wander field (up to ±10°, correlation 48–160 px), gives
an in-plane unit vector `u` per pixel. Layer k is read at in-plane offset `(k − face)·u` and depth
`face + (k − face)·√(1 − |u|²)`. The face is the window's written face, measured from the data, so that layer stays in
place and the labels stay registered. Fibres slant through the layers and the sheet looks thicker, as when a mesh's
normals miss the sheet's. Past the window's edge the sampling is mirrored.

## The quality field (geom_aug.quality_field, off by default)

`x → m + c(x − m) + o` around the per-layer local mean `m` (12 px), with `c` (0.64–1.57) and `o` (up to 12 % of the
air-to-papyrus span) smooth across the window and `c` ramping slightly with depth. Signal and noise scale together, so
nothing is lost. The stored models already ignore it, so it is off (`{"quality": {"p": 0.3}}` turns it on).

After either augmentation, the window's robust normalisation constants are recomputed exactly as the data workers
compute them.

**Not included: weakened ink.** Attenuating the ink at labelled pixels would leave labels claiming ink the image no
longer shows, and its texture change would mark the labelled strokes. Contact already weakens the ink cue in the
physical way, by filling the air the ink stood proud into. Scanner effects (blur, noise, low resolution, illumination)
are in the curated graph already, and the corpus has survey and Diamond scans.

## Files

| File | What |
|---|---|
| `../../src/ink9um_train/geom_aug.py` | the augmentations, `install` (patches `GpuAugment` at class level), `install_from_env` |
| `../../src/ink9um_train/train.py` | `geom_aug.install_from_env(augment.GpuAugment)` after `augment.install`: off unless `INK9UM_GEOM_AUG` is set |
| `../../tests/test_geom_aug.py` | CPU tests: constants, written sheet exact, far donor no-op, labels, identity, registration with mirroring, oblique pivot and slant, quality field, the scale axes (voxel size registered, a zoom-out's mirrored ring unsupervised, thickness and in-plane decoupled, depth mirrored past the ends), tiered draws, the strong-draw cap, the depth blur (noise kept), the ink edit (identity, reversal, texture kept, follows the face not the layer, supervised ink only), low-pass, spec checks |
| `common.py` | the mini set's layout, training-like windows, the raw batch the curated graph receives, figure helpers |
| `verify_unit.py` | invariants T1–T15 → `results/unit.json` |
| `verify_items.py` | whole items augmented as training would: `build` (`--only`), `job` (inference), `score`, `calib`, `donor` → `results/items_*` |
| `verify_render.py` | `results/contact_xsec.png`, `flatten_views.png`, `oblique_quality_*.png`, `ink_faces.png`, `ink_xsec.png`, `scale_xsec.png`, `scale_faces.png` (`--only`) |
| `covariates.py` | the depth-structure measures (openness, front fill, contact) |
| `gap_collapse_thick.py` | the reference (real next windings moved in, from thick renders) and the mini set |
| `hook_finetune.py` | the same augmentation in the iteration pipeline's fine-tune jobs (`ink9um_job.py` `hook`) |
| `verify_scenarios.py` | round 3: scan / conversion / sheet / ink perturbations of the held-out parts, read by the stored models → `results/scenarios.*` |
| `cross_scan/` | Paris 4 w02, ESRF vs Diamond: profiles, registration check, perturbations (`w02_inkprof.py`: the round-4 re-test) → `results/cross_scan.txt` |
| `stress/` | round 5, inference only: `stress_items.py` (each axis past its range, combinations) → `results/stress_items.*`; `diamond_forward.py` (the fine scan made Diamond-like step by step, the reverse) → `results/diamond_forward*`; `rescore_dls.py` (the Diamond render by subset) |

## The training run

The run and its commands: the release's [`training/README.md`](../../../../../training/README.md) §5 (D1). Machine: a GPU
with at least 32 GB (D at batch 64 with activation checkpointing peaked at 25.4 GiB on an RTX 5090). The augmentation
adds about 0.07 s to a 0.65 s step on an RTX 5090 (0.18 s per batch of 64 on an RTX PRO 4000).

## Verification, to repeat on another box

On a box with the depth-search archive (`/workspace/de`: `data/`, `thick/`), the model weights, and the iteration
pipeline for inference:

```bash
python gap_collapse_thick.py --de /workspace/de --out /workspace/geom/mini
python verify_unit.py   --mini /workspace/geom/mini
python verify_render.py --mini /workspace/geom/mini
python verify_items.py build --mini /workspace/geom/mini --out /workspace/geom/items
python verify_items.py job   --mini /workspace/geom/mini --out /workspace/geom/items --model A=<A.pth> --model C=<C.pth> --model D=<D.pth>:r3d50
<iteration>/.venv-official/bin/python <iteration>/src/ink_iter/ink9um_infer.py /workspace/geom/items/job.json
python verify_items.py score  --mini /workspace/geom/mini --out /workspace/geom/items
python verify_items.py donor  --mini /workspace/geom/mini --out /workspace/geom/items
python verify_items.py calib  --mini /workspace/geom/mini --out /workspace/geom/items --horizon 7
```
