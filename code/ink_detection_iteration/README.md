# ink_detection_iteration

Iterative ink detection on the sheets of an unread Herculaneum scroll, following the official route that read
PHerc. 1667: read the scroll with models trained elsewhere, label the ink that becomes visible, fine-tune on those
labels, read again, with one sheet held out, never labelled or trained on, as the evidence.

1. **Render:** every sheet rendered from the CT along its mesh (33 layers, one pixel per voxel).
2. **Iteration 0:** the 9 µm models A, B, C, D and E (the mean of A–D) read every sheet, each shown beside its
   automatic-label rules; F adds up their green and red. D1 is optional: a sample whose `pipeline.yaml` names it
   reads it too.
3. **Label:** you mark ink and no ink on the training sheets (green / orange / red / blue).
4. **Iterate:** chosen approaches (A by default) are fine-tuned on your marks plus automatic labels and read every sheet
   again.
5. **Judge:** on the held-out sheet, across iterations, against the depth-reversed reading as a control.

[`docs/METHOD.md`](docs/METHOD.md) describes every step and the labelling rules; [`docs/METRICS.md`](docs/METRICS.md)
holds the measurements behind the choices as they were made. The release's summary of the models and every metric on
one protocol: [`../../models/README.md`](../../models/README.md), [`../../SUPPLEMENTARY.md`](../../SUPPLEMENTARY.md); the
commands end to end: [`../../RUNBOOK.md`](../../RUNBOOK.md).

## The approaches

| | Model (folder in `$INK_MODELS`) | Window | Reading (passes) | Rules: green / orange / red |
|---|---|---|---|---|
| **A** | `ink9um_all1-w256/A_ckpt_035000.pth` | 256 px | plain + 180° (2) | ≥ 0.75 / ≥ 0.6 / ≤ 0.28 |
| **B** | `ink9um_all1-p128/ckpt_035000.pth` | 128 px | plain + 180° (2) | ≥ 0.743 / ≥ 0.6 / ≤ 0.307 |
| **C** | `ink9um_all1-w256-pt1/C_pt1_avg_20k-30k.pth` | 256 px | 180° + vertical flip (2) | ≥ 0.765 / ≥ 0.665 / ≤ 0.27 |
| **D** | `ink9um_all1-r3d50/D_greedy_5k-20k-25k.pth` (`arch: r3d50`) | 256 px | plain + depth ×1.25 / in-plane ×0.8 + 180° (3) | ≥ 0.75 / ≥ 0.615 / ≤ 0.26 |
| **D1** (optional) | `ink9um_all1-r3d50-geom/d1_avg_20k-25k.pth` (`arch: r3d50`) | 256 px | the mean of 20 test-time views (20) | ≥ 0.785 / ≥ 0.625 / ≤ 0.245 |
| **E** | no model: the mean of A, B, C and D's probabilities | theirs | theirs (9) | ≥ 0.70 / ≥ 0.60 / ≤ 0.30 |
| **F** | a panel, not a reading: the green and red of the approaches shown, added up per pixel | – | – | each approach's own |

Every approach is also read depth-reversed (the decoy of the label-free cut). Green = almost certainly ink (the
probability smoothed 0.05 mm at or above the threshold), orange = very likely ink (shown, never trained on), red =
almost certainly no ink (the maximum within ± 0.27 mm at or below it). What each finds on the held-out labelled items:
[`../../SUPPLEMENTARY.md`](../../SUPPLEMENTARY.md) §2–§6.

### Optional second grid: `<short>__tta.jpg` (`ink-iter tta <scroll> [--iteration k] [--sheets S1,S2]`)

A, B, C and D each read through the same 20 test-time views (forward only): the 8 rotations / mirrors of the square,
in-plane ×0.8–1.3, depth ×0.85–1.25, the model's layer window moved ±1–2 layers, a 0.8 px blur ([`docs/METHOD.md`](docs/METHOD.md) §5.1).

**Layout** (rows of map | labels, like `__compare.jpg`): AM | AU / BU | CU / DU | All. AM shows the mean of A's views;
the unions show their maximum. Green and red are shaded by agreement (how many views mark the pixel); magenta marks
disagreement, green and red votes on one pixel.

| Panel | What it is | Green: ink found / real errors¹ | Red: no ink found / wrong | Production reading, same metrics |
|---|---|---|---|---|
| **AM** | A, the mean of its 20 views; green ≥ 0.715, red ≤ 0.28 (green set to A's purity) | 37.2 % / 0.45 % | 23.5 % / 0.07 % | A: 29.7 % / 0.46 %; 23.2 % / 0.25 % |
| **AU** | A, the union of its 20 views: green where any view is green (≥ 0.75), red where any is red (≤ 0.28) and none green | 48.1 % / 3.1 % | 49.2 % / 1.52 % | A: 30.7 % / 0.5 %; 23.2 % / 0.25 % |
| **BU** | B, the same union (≥ 0.743, ≤ 0.307) | 32.8 % / 1.4 % | 42.7 % / 1.45 % | B: 17.0 % / 0.3 %; 16.2 % / 0.16 % |
| **CU** | C, the same union (≥ 0.765, ≤ 0.27) | 43.0 % / 2.6 % | 37.3 % / 0.79 % | C: 28.1 % / 0.4 %; 16.1 % / 0.02 % |
| **DU** | D, the same union (≥ 0.75, ≤ 0.26) | 51.3 % / 2.2 % | 9.8 % / 0.75 % | D: 32.5 % / 0.3 %; 3.0 % / 0.00 % |
| **All** | one panel: AM–DU's green and red together | not scored | not scored | – |

¹ On the 8 held-out labelled items (`../ink_detection/ink9um_train/experiments/tta20`): found = the share of the
labelled ink (red: no ink) marked; real errors = wrong green farther than 0.1 mm from labelled ink, as a share of the
green; red wrong = the share of the red that is ink. The unions are a wide net (1.5–1.9× the ink at 5–10× the real
errors), not labels on their own; they feed the automatic labels of `--tta-labels` ([`docs/METHOD.md`](docs/METHOD.md) §6.2).

## Setup (once per machine)

Linux x86_64 with an NVIDIA GPU (24 GB for batch 16; the batch-8 fine-tunes fit 6 GB), `curl`, `git`, `tar`; ~40 GB
of disk plus the scans' chunks and renders. The folder `../ink_detection/ink_train` must sit beside this one (its
`uv.lock` pins the environment).

```bash
bash scripts/deploy.sh root@<host> <port>             # optional: the code to /workspace/vesuvius on a GPU machine
cd /workspace/vesuvius/ink_detection_iteration
bash scripts/setup.sh                                 # safe to re-run; every check must print PASS
source scripts/env.sh                                 # in every new shell
```

`setup.sh` builds `.venv` (Python 3.13, the pinned versions; torch 2.10 / CUDA 12.8) and `.venv-official` (the vendored
ScrollPrize/villa package, `villa/`, commit 542c6dea, MIT: the official trainer and inference), installs `s5cmd`,
downloads the models from the release (each checked against its `SHA256SUMS`; `--no-models` skips it), writes
`$WORKSPACE/.env`, and runs `ink-iter doctor` (each model predicts a synthetic surface through its real inference
code). `docker/Dockerfile` wraps the same script.

**On Windows** (Git Bash; a 6 GB GPU fine-tunes at batch 8, the setting of PHerc0211's iteration 1): `conda env create -f
scripts/env_windows_conda.yml` (torch 2.8 / CUDA 12.8, tensorstore 0.1.85), then `source scripts/env_windows.sh` and
`"$INK_PY" -m ink_iter.cli <command> ...`. One environment runs both the pipeline and the official code (`villa/` on
`PYTHONPATH`); CT chunks download over HTTPS when `s5cmd` is absent.

## Run

```bash
mkdir -p iterations/Custom/MySample && cp -r <sheet>.tifxyz iterations/Custom/MySample/
# iterations/Custom/MySample/sheets.json: the scan and the sheets (../../pherc0211/samples/PHerc0211/ is a complete example)
python scripts/custom_sample.py iterations/Custom/MySample/sheets.json
ink-iter start MySample --holdout <short>             # render, split, iteration 0 (A-E, F)
ink-iter tta MySample --iteration 0                   # optional: A-D through 20 test-time views
```

Then, per iteration:

1. **Look** at `iterations/<sample>/latest/` (from another machine: `python scripts/sync.py pull root@<host> <port> <sample>`).
2. **Draw** on the map panels (left column) of a training sheet's `<short>__compare.jpg`: green = certain ink, orange =
   very likely ink, red = no ink, blue = a whole letter ([`docs/METHOD.md`](docs/METHOD.md) §6). `ink-iter grid-marks
   <sample>` paints the marks into the sheet's `<short>__draw.png` (`sync.py push` sends them back).
3. **Check** with `ink-iter labels <sample>` (areas by kind, `<short>__labels_check.png`).
4. **Train and read** with `ink-iter next <sample>`: the iteration's model (A at first) fine-tuned on your marks and
   the automatic no ink; every sheet read again. `--model B|C|D` fine-tunes another approach, `--model A,C` several
   on the same labels, `--auto-models A,C` takes the automatic labels from several approaches' rules, `--tta-labels`
   from the 20-view grid ([`docs/METHOD.md`](docs/METHOD.md) §6.2, §7).
5. **Judge** the held-out sheet: `latest/validation/<sheet>/<short>__progress.jpg` (every fine-tuned model per
   iteration) and `history/LINEAGE.md` (how each iteration was made, the held-out sheet's numbers).

| Command | Does |
|---|---|
| `ink-iter doctor` | the GPU and the models A, B, C, D on a synthetic surface |
| `ink-iter start <sample> [split options]` | `render` + `init` + `predict` (iteration 0) |
| `ink-iter render <sample>` | the CT around every sheet → `data/renders/<sample>/<sheet>/` |
| `ink-iter init <sample> [--holdout S] [--holdout-area MM2 --holdout-from top\|bottom \| --holdout-rows A:B] [--dry-run] [--force]` | the split: held out the largest sheet ≥ 4 cm² (or a band of its rows), the rest training |
| `ink-iter init <sample> --add-training [SHEET …]` | sheets outside the split join it as training sheets |
| `ink-iter predict <sample> [--iteration k]` | an iteration's models on every sheet → `history/`, then `latest/` |
| `ink-iter ink9um <sample>` | iteration 0's approaches only (the maps already made are kept) |
| `ink-iter grid-marks <sample> [--dry-run]` | marks drawn on the grids' map panels → `<short>__draw.png` |
| `ink-iter labels <sample> [label options]` | what training would use, by kind (the options as for `next`) |
| `ink-iter next <sample> [--model A\|B\|C\|D\|D1\|A,D…] [--steps n] [--from k] [--auto …] [--auto-models A,C] [--tta-labels …] [--batch 8] [--max-ink-share x] [--drawn-weight w]` | the next iteration: models fine-tuned, every sheet read |
| `ink-iter experiment <sample> --name N [--model …] [training options] [--augmentation curated] [--geom-aug default]` | the same fine-tune into `experiments/<name>/`, iterations untouched |
| `ink-iter experiment <sample> --name N --model A\|B\|C\|D [--checkpoint <file>] [--on <sample>] [--title T]` | read only: those weights on every sheet |
| `ink-iter promote <sample> <experiment>` | an experiment becomes the next iteration as it is |
| `ink-iter rollback <sample> <k>` | back to iteration k (later iterations removed, drawings backed up) |
| `ink-iter tta <sample> [--iteration k] [--sheets S1,S2]` | the optional second grid → `<short>__tta.jpg` |
| `ink-iter redraw <sample> [<experiment>]` | every image again from the stored maps |
| `ink-iter status <sample>` | iteration, split, labelled areas |

Every option: `ink-iter <command> --help`. `ink-iter download <scroll> --repo <dataset>` reads extraction archives in the
layout `src/ink_iter/archive.py` describes.

## What you look at

```
iterations/<sample>/
  state.json                      the split, the iteration, how each iteration was made
  latest/                         the newest iteration (replaced each time; drawings kept)
    training/<sheet>/
      <short>__compare.jpg        the grid at 1/4 resolution: per approach its map | its rules on the CT surface
                                  (green certain ink, orange very likely, red no ink); F: their green and red added up
      <short>__tta.jpg            optional (`ink-iter tta`): AM, AU, BU, CU, DU, each its map | its green and red; All
      <short>__approaches.json    per approach: its rules' areas, its label-free cut, share above 0.5; agreements
      <short>__draw.png           the drawing (after grid-marks): the iteration's model's map in gray + your marks
      <short>__prediction.png     the iteration's model's probability on a fixed scale (black ≤ 0.25, white ≥ 0.75)
      <short>__overlay.jpg        the CT surface darkened where that model predicts ink
      <short>__ct_surface.jpg     the surface layers (fibres); __ct_max.jpg: bright deposits
      <short>__labels_check.png   after `ink-iter labels`; __labels_used.png: what trained the iteration's models
    validation/<sheet>/           the held-out sheet: the same images, no drawing, plus <short>__progress.jpg
  history/LINEAGE.md              every iteration in one table
  history/<folder>/               each iteration as made: report.md, labels/, training/, validation/, _sheets/ (maps)
  drawing_backups/                every drawing before an image was painted under it
  experiments/<name>/             `ink-iter experiment`
```

All images of a sheet share one pixel grid, one pixel per scan voxel.

## Code

| Path | Contents |
|---|---|
| `src/ink_iter/` | the pipeline: `archive` (sheets), `grid`, `ct` (scan chunks, GPU sampling), `render`, `guard`, `approaches` (the readings, ranks, the label-free cut, the rules, the grid), `tta` (the optional second grid), `ink9um_infer` (the inference engine, in `.venv-official`), `labels`, `gridmarks`, `ink9um_finetune` + `ink9um_job` (the fine-tune, in `.venv-official`; the stored models' augmentation `ink9um_augment` + `ink9um_fast_io`, the depth warp `ink9um_depthwarp`, D1's geometric / contact / ink augmentation `ink9um_geom_aug`, vendored from ink9um_train), `ink9um_r3d` (the PHerc. 1667 network of D and D1), `iteration` (split, folders, loop), `experiment`, `doctor`, `cli`; helpers `images`, `zarrs`, `paths`, `config`, `log` |
| `config/iteration.yaml` | every default: render, labels, the models and their rules, the fine-tune, the grid |
| `iterations/<…>/<sample>/pipeline.yaml` | optional, per sample: `approaches` (the approaches it uses, the first = the iteration's model; D1 only when named) and overrides of config sections |
| `scripts/` | `setup.sh`, `env.sh`, `env_windows.sh` + `env_windows_conda.yml`, `deploy.sh`, `sync.py`, `custom_sample.py`, `vc3d_ink_overlay.py` (an approach's map of a sheet as a VC3D overlay volume) |
| `development/` | tools run beside the CLI, each explained in its docstring: `add_fine_tune.py`, `grid_diff_marks.py`, `tta_grid_marks.py`, `tta_labels_set.py`, `crop_sheet.py`, `read_both_orders.py`, `replay_fine_tune.py`, `rerun_job.py`, `export_weights.py` |
| `villa/` | ScrollPrize/villa's `vesuvius` package at commit 542c6dea (MIT), changed in three files for per-pixel loss weights (`villa/VENDORED.md`) |
| `tests/` | synthetic tests, no GPU (`PYTHONPATH=src python -m pytest tests`) |
| `docs/` | `METHOD.md`, `METRICS.md` |
| `docker/` | the same environment as an image |
