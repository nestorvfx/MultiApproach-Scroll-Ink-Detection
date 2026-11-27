# Runbook: every step as commands

`$D` is this repository (a clone of it); `$W` the model repository as downloaded from Hugging Face (the weights and
their cards). Commands run from the pipeline folder `$D/code/ink_detection_iteration/` (or a copy of it) unless a step
says otherwise. `ink-iter` is the pipeline's CLI (on
Windows: `"$INK_PY" -m ink_iter.cli`). Tokens are passed as environment variables, never written into a file.

| Step | What | GPU |
|---|---|---|
| 1 | environment | – |
| 2 | the weights | – |
| 3 | any model on any sheet (a tifxyz): render, read, rules, grid | yes |
| 4 | D1 in the pipeline | yes |
| 5 | test-time views, the recommended readings | yes / no |
| 6 | labels and fine-tuning; a recorded fine-tune replayed | yes |
| 7 | training the models again; scoring on the held-out items | yes |
| 8 | VC3D overlay, tests | – |

## 1. Environment

Linux x86_64 with an NVIDIA GPU (24 GB for batch 16; the batch-8 fine-tunes fit 6 GB), ~40 GB of disk plus the
renders, `curl`, `git`, `tar`:

```bash
bash $D/code/ink_detection_iteration/scripts/deploy.sh root@<host> <port> [ssh key]   # code to the GPU machine by tar
cd /workspace/vesuvius/ink_detection_iteration                                     # on the GPU machine
bash scripts/setup.sh                 # .venv (Python 3.13, ../ink_detection/ink_train/uv.lock), .venv-official
                                      # (Python 3.14, the vendored villa package, its uv.lock), s5cmd, the models
                                      # A, B, C, D, D1 from the release into $INK_MODELS (--no-models: step 2)
source scripts/env.sh                 # in every new shell
```

On Windows (a 6 GB GPU fine-tunes at batch 8, the setting of PHerc0211's iteration 1): `conda env create -f scripts/env_windows_conda.yml`
(Python 3.12, torch 2.8 / CUDA 12.8), then `source scripts/env_windows.sh`. A Dockerfile for the same environment:
`docker/Dockerfile`.

## 2. The weights

```bash
uvx --from huggingface_hub hf download nestorvfx/Five-Ink-Detection-Models-plus-Extras --local-dir 5-models   # ~11 GB
W=$PWD/5-models
(cd $W && sha256sum -c CHECKSUMS.sha256)
# the five models where the pipeline reads them ($INK_MODELS, default /workspace/models)
for d in A_ink9um_all1-w256:ink9um_all1-w256 B_ink9um_all1-p128:ink9um_all1-p128 C_ink9um_all1-w256-pt1:ink9um_all1-w256-pt1 \
         D_ink9um_all1-r3d50:ink9um_all1-r3d50 D1_ink9um_all1-r3d50-geom:ink9um_all1-r3d50-geom; do
  mkdir -p $INK_MODELS/${d#*:} && cp $W/models/${d%%:*}/{*.pth,SHA256SUMS} $INK_MODELS/${d#*:}/; done
ink-iter doctor                       # the GPU; A, B, C, D load and predict a synthetic surface
```

Only the cards and the five models (1.2 GB of weights); every other checkpoint stays in `models/*/checkpoints/`:

```bash
R=nestorvfx/Five-Ink-Detection-Models-plus-Extras
uvx --from huggingface_hub hf download $R --local-dir 5-models --exclude "*.pth"
uvx --from huggingface_hub hf download $R models/A_ink9um_all1-w256/A_ckpt_035000.pth \
    models/B_ink9um_all1-p128/ckpt_035000.pth models/C_ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth \
    models/D_ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth models/D1_ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth --local-dir 5-models
(cd 5-models && sha256sum -c --ignore-missing CHECKSUMS.sha256)
```

## 3. Any model on any sheet

A sheet is a tifxyz mesh with its flattening (the official format). Make it a sample, then render and read:

```bash
mkdir -p iterations/Custom/MySample && cp -r <sheet>.tifxyz iterations/Custom/MySample/
# iterations/Custom/MySample/sheets.json: the scan (scroll, volume id, level-0 pitch, the volume's URL) and the sheet
# (name, short, role "held out" or "training", flat, mesh); pherc0211/samples/PHerc0211/sheets.json is a complete example
python scripts/custom_sample.py iterations/Custom/MySample/sheets.json
ink-iter start MySample --holdout <short>   # render (the CT chunks the sheet passes through, from the open-data bucket),
                                            # split, iteration 0: A, B, C, D, E, F
ink-iter status MySample
```

Output per sheet in `iterations/Custom/MySample/latest/<split>/<sheet>/`: `<short>__compare.jpg` (each approach's map
beside its green / orange / red on the CT surface; F), `<short>__approaches.json` (areas, shares, the label-free cut,
agreement), `__prediction.png`, `__overlay.jpg`, `__ct_surface.jpg`, `__ct_max.jpg`; whole-sheet maps in
`history/iter_00/_sheets/<sheet>/ink9um_views/<approach>.npz` (each view, forward and `|r` depth-reversed; E: `mean`).
A sample's `pipeline.yaml` (`approaches: [A, B, C, D, E]`) narrows the approaches.

Any one checkpoint read only (a stored model, a checkpoint from `models/*/checkpoints/`, a fine-tune):

```bash
ink-iter experiment MySample --name read_D_ckpt40k --model D --checkpoint <file> --title "D, checkpoint 40k"
```

## 4. D1 in the pipeline

D1 is delivered with its own reading and rules (`models/D1_ink9um_all1-r3d50-geom/approach.yaml`: the 20k–25k average,
the mean of 20 views, green 0.785 / orange 0.625 / red 0.245). `config/iteration.yaml` holds the same entry in
`references.models`, marked `optional: true`: the default grid stays A–E and F. To read D1 with every approach at
iteration 0, name it in the sample's `pipeline.yaml` (`approaches: [A, B, C, D, E, D1]`; its weights in
`$INK_MODELS/ink9um_all1-r3d50-geom/`, step 1 or 2; E stays the mean of A–D); then `ink-iter ink9um <sample>` reads it
(the maps already made are kept), F adds its green and red to the others', and `--model D1` fine-tunes it with its
training augmentation (`fine_tuning/README.md` §4).

The same reading as one inference job, without the configuration (the pipeline's own job for PHerc0211's iteration 0,
every approach on both sheets, is `pherc0211/jobs/iter_00_ink9um_infer.json`):

```bash
cat > d1_job.json <<'EOF'
{"models": [{"id": "D1", "path": "<INK_MODELS>/ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth", "arch": "r3d50",
             "views": ["base","rot90","rot180","rot270","flipx","flipy","transpose","transverse","xy0.8","xy0.9","xy1.15",
                       "xy1.3","rs1.25_0.8","rs0.85_1","rs1.15_1","dz-2","dz-1","dz1","dz2","blur0.8"],
             "directions": ["f"], "stored": true}],
 "renders": [{"id": "<short>", "dir": "data/renders/<sample>/<sheet>", "out": "<out dir>", "surface_layer": 16}],
 "batch_size": 32}
EOF
.venv-official/bin/python src/ink_iter/ink9um_infer.py d1_job.json     # every view's map, forward
```

D1's probability is the mean of the 20 maps; its rules are those of `approach.yaml`.

## 5. Test-time views and the recommended readings

```bash
ink-iter tta <sample> --iteration 0 [--sheets S1,S2]   # A-D through 20 views: <short>__tta.jpg (AM, AU, BU, CU, DU, All)
```

The readings recommended by the held-out measurements (`SUPPLEMENTARY.md` §5) need no inference beyond iteration 0's
9 passes; they are computed from the stored maps (`ink9um_views/<approach>.npz`: each approach's probability = the mean
of its forward views):

| Output | From the maps | Rule |
|---|---|---|
| detection | D's probability | – |
| green | E's probability (the mean of A, B, C, D) | smoothed by a Gaussian of 0.05 mm, ≥ 0.695 |
| red | per pixel the mean of the middle two of A, B, C, D | its maximum within ± 0.27 mm ≤ 0.31, at least half of that window on the sheet |
| D1 only: green / red | the minimum / maximum over D1's 8 symmetry views | the minimum smoothed ≥ 0.75 / the maximum's ± 0.27 mm maximum ≤ 0.29 |

The pipeline's grid shows E and each approach at their own rules (`approaches.certain_tiers`); these combinations are
not built into it: they are made from the stored maps as in the table.

## 6. Labels and fine-tuning

The loop, the colours, the automatic labels and the fine-tune settings: `fine_tuning/README.md`. A recorded fine-tune
replayed on exactly its recorded training arrays (PHerc0211's iteration 1; the training sheet's render made first by
`ink-iter render` on a sample holding site1s2):

```bash
R=$D/pherc0211/iteration_1/fine_tune_runs/iter_01_D_w4_tta00v2r2_ink9um
python development/replay_fine_tune.py $R/job.json --out-dir runs/replay/it1_D \
    --recipe villa/vesuvius/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json \
    --init $INK_MODELS/ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth \
    --renders data/renders/<sample> --labels $R/labels
# then the printed command: .venv-official/bin/python src/ink_iter/ink9um_job.py runs/replay/it1_D/job.json
```

## 7. Training and scoring

`training/README.md` (A, B, C, D, D1 and the all1 data; the scoring commands, §6). Without a GPU, every held-out number
of `SUPPLEMENTARY.md` is in its record (`models/*/reports/`, `code/ink_detection/ink9um_train/experiments/*/results/`).

## 8. VC3D overlay, tests

```bash
python scripts/vc3d_ink_overlay.py <sample> <sheet short> [--approach C] [--iteration 0] [--half 4] [--out DIR]
                                            # an approach's map as a VC3D overlay volume (OME-Zarr, the CT's size)
PYTHONPATH=src python -m pytest tests       # CPU: 91 passed, 2 skipped
cd ../ink_detection/ink9um_train && PYTHONPATH=src python -m pytest tests   # 74 passed, 7 skipped (2 need the official vesuvius package)
cd ../ink256_pretraining && PYTHONPATH=src:../ink9um_train/src python -m pytest tests   # 8 passed
```
