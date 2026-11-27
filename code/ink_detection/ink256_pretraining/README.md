# ink256_pretraining

> Development record, as run and dated. The release's summary (the models, their files, every metric on one protocol) is [`models/`](../../../models/README.md) and [`SUPPLEMENTARY.md`](../../../SUPPLEMENTARY.md); the numbers here are those of each study's own protocol.

Self-supervised pretraining of the production 9 µm ink network (`ink9um_all1-w256`: the official
`vesuvius_unet_3d_stem_2d`, 17 × 256 × 256 at ~9.6 µm, 47.9 M parameters) on flattened sheets rendered from every
scroll scan with an official surface prediction. Then A's own supervised recipe, started from the pretrained weights.

**Outcome (2026-10-06): production pipeline C.** The fine-tune's average of checkpoints 20k + 25k + 30k, read 180° +
vertical flip: the release's `models/C_ink9um_all1-w256-pt1/`.
- **Sentinel:** it scores highest of 371 pipelines (ink found at FPR 0.5 %, mean over 8 held-out items: 0.363 against
  A's 0.323). Counted in ink area it is level with A, and its label-free cut is the cleanest.
- **Automatic labels:** it needs its own thresholds (green ≥ 0.765, orange ≥ 0.665, red ≤ 0.27).
- Details: `docs/RESULTS.md`, `../ink9um_train/README.md` ("Production model").

| Read | For |
|---|---|
| `docs/RESULTS.md` | the result: pretraining, fine-tuning, the comparison with A (sentinel, ink areas, views, single checkpoints, automatic labels) |
| `docs/METHOD.md` | what is done and why: data, budget, sheet extraction, pretraining objective, hand-off |
| `docs/EVALUATION_PLAN.md` | the evaluation's protocol and rules, fixed before any score |
| `docs/DATA_SOURCES.md` | every official CT volume, m7, normal grid and mesh, how to fetch them, the sentinel's meshes |
| `configs/` | `volumes.json` (41 volumes), `extract.json`, `pretrain.json`, `sentinel.json` → `exclusions.json`, `reference/` (A's training config and run record) |

## Where everything is

| What | Where |
|---|---|
| Pretrained model `pt1`: export (official checkpoint, fresh ink head), weights at 5k–21,890, resumable state; metrics | the release's `models/pretrained/C_pt1_masked_reconstruction/` (`records/`, `checkpoints/`) |
| Fine-tune `all1-w256-pt1`: checkpoints 5k–30k, the 30k complete state, config, records | the release's `models/C_ink9um_all1-w256-pt1/` (`records/finetune/`, `checkpoints/`) |
| Pipeline C's model `C_pt1_avg_20k-30k.pth`, card, reports | the release's `models/C_ink9um_all1-w256-pt1/` |
| Pretraining data: 41 volumes, 17,234 cm², 63,389 patches | made by `ink256pt extract` from the open data (below) |

## What runs where

- **Extraction** (`ink256pt extract`), per volume:
  - a coarse overview, then a plan of sites spread over the scroll;
  - per site, the m7 and CT chunks around a small oriented box; sheets fitted on the GPU, unwrapped, rendered
    (21 layers) and stored as compressed patches;
  - until the volume's area budget is met: 450 cm² × the volume's weight, 1.2 for the 22 prize volumes and 0.8 for
    the others. Resumable.
- **Pretraining** (`ink256pt pretrain`): masked reconstruction of A's network on the patches, with A's augmentation on
  the GPU.
  - Schedule: warm-up / stable / decay; the stop is a person's decision (`touch <run>/COOLDOWN` starts a 4k-step
    cool-down).
  - Resumable from `latest.pth`.
- **Export / fine-tuning** (`ink256pt export`, `ink256pt finetune-data`, `ink256pt finetune`): an official checkpoint
  (fresh ink head, step −1) that A's supervised recipe (ink9um_train, layout all1) starts from with `weights_only`. A's
  data are rebuilt and checked item by item against A's recorded splits.
- **Evaluation** (`ink256pt evaluate`): A's sentinel items, metrics and bootstrap draws (ink9um_train), the protocol of
  `docs/EVALUATION_PLAN.md`.

## Machine (the run, 2026-10-05)

| Stage | Machine | Time |
|---|---|---|
| Extraction, 41 volumes, 6 at a time | RTX 3090 box, 23 CPUs, 45 GB RAM, ~180 MB/s from S3 | ~2.6 h; 376.5 GB of patches |
| Pretraining, 21,890 steps × 64 | the same | 4.4 h (~88 samples/s) |
| Fine-tuning 0–5k | the same | ~1 h. Its first validation hit the box's 45 GB RAM limit: fine-tuning needs more |
| Fine-tuning 5k–30k, evaluation | RTX 4090 box, 64 CPUs, 240 GB RAM | 2.8 h; evaluation ~82 min |

Disk: extraction and pretraining need ~420 GB; fine-tuning ~110 GB (the patches can go once they are on Hugging Face).

## Commands

From the local machine (code reaches a box by tar over ssh; this also sends ink9um_train, whose environment is reused):

```bash
bash scripts/deploy.sh root@<host> <port>
```

On the box:

```bash
cd /workspace/vesuvius/ink_detection/ink256_pretraining
bash scripts/setup.sh                    # ink9um_train's environment (villa's locked torch for the driver) + this
                                         # package, PT_* paths in /workspace/.env, `ink256pt selftest`, unit tests
source scripts/env.sh
ink256pt volumes --check                 # every volume's CT and m7 reachable, on one grid
ink256pt exclusions                      # the sentinel's official meshes -> configs/exclusions.json (required)
JOBS=6 bash scripts/run_extract.sh >> /workspace/logs/extract_all.log 2>&1 &   # all 41, in configs' order; resumable
setsid nohup ink256pt hf-push --loop > /workspace/logs/hf_push.log 2>&1 < /dev/null &   # each finished volume -> HF
ink256pt status                          # area, patches, crop origins and disk per volume
setsid nohup ink256pt pretrain --run pt1 > /workspace/logs/pt1.log 2>&1 < /dev/null &   # resumes if pt1 exists
touch /workspace/pt_runs/pt1/COOLDOWN    # the stop decision: a 4k-step cool-down, then final.json
ink256pt export --ckpt /workspace/pt_runs/pt1/step_021890.pth --out /workspace/pt_runs/pt1/export.pth
bash scripts/finetune_data.sh            # A's all1 data (the prepared data, ~92 GB), checked against A's splits
source ../ink9um_train/scripts/env_all1.sh
ink256pt finetune --run all1-w256-pt1 --init /workspace/pt_runs/pt1/export.pth --stop-at 30000
# resume: ink9um prod train --run all1-w256-pt1 --patch 256 --compile --stop-at 30000 --resume <ckpt>
ink256pt evaluate                        # the sentinel comparison with A (stage 1 single models, stage 2 views)
```

## Checks

- **`ink256pt selftest` (GPU):**
  - chunk-pool sampling equals grid_sample;
  - unwrap geometry (rows / columns one voxel apart, normals toward the axis, points on the surface);
  - A's network with the reconstruction head runs forward / backward with no leak of hidden columns;
  - the export loads strictly into the official model.
- **`pytest tests`:** the geometry, patch storage round trip, masking ratio, crop origins, sentinel zones, and the
  splits comparison against A's record.
- **`ink256pt qa-mesh <volume>`:** fitted sheets against official meshes traced on the same scan (docs/METHOD.md §3).
- **The evaluation's own check:** A's two production models, re-run on the evaluation machine, reproduce A's stored
  sentinel scores (0.3062 / 0.2778 against 0.3063 / 0.2778).

## Layout

```
configs/      volumes.json · extract.json · pretrain.json · sentinel.json · exclusions.json · reference/
docs/         RESULTS.md · METHOD.md · EVALUATION_PLAN.md · DATA_SOURCES.md
scripts/      deploy.sh · setup.sh · env.sh · run_extract.sh · finetune_data.sh
src/ink256_pretrain/
  remote.py     zarr v2 arrays over HTTPS (keep-alive, retries; absent chunk = 0)
  volumes.py    the volume registry
  overview.py   axis, radii, material map from a coarse CT level
  plan.py       sites over the scroll, stratified order, exclusion check
  exclusions.py sentinel zones from official meshes; checks
  pool.py       GPU chunk pool: trilinear gathers from exactly the chunks needed
  sheetfit.py   local frame from the m7's structure tensor; crossings; multi-block seeds; growth; gates
  render.py     unwrap (rows / arc columns one voxel apart), 21-layer rendering, texture gate, crop origins
  store.py      zarr v2 patches written / read directly (numcodecs), index, state
  extract.py    the per-volume driver (budget, resume, previews)
  augment.py    A's GPU augmentation (byte-identical copy of ink9um_train's)
  data.py       crop sampler (volume -> patch -> origin -> depth window), normalisation constants
  mae.py        A's network + reconstruction head, column masking, loss
  train.py      the pretraining loop (warm-up / stable / decay, COOLDOWN, plateau signal)
  export.py     pretrained -> official checkpoint (fresh ink head)
  finetune.py   A's all1 data (w07 re-check replayed, splits checked against A's) and A's recipe from the export
  evaluate.py   the sentinel comparison with A (EVALUATION_PLAN.md)
  publish.py    extracted volumes -> the public HF dataset;  qa.py  fitted sheets vs official meshes
  selftest.py, cli.py
tests/        test_core.py
```
