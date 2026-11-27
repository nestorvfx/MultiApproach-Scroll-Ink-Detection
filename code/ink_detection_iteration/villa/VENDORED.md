# ScrollPrize/villa — the `vesuvius` package, kept in this repository

Source: https://github.com/ScrollPrize/villa
Commit: 542c6deac11a14986c471fdea97525aa030ef075 (2026-09-28, "fiber: match the version 4 message in the parse test and code_structure doc (#1902)")
License: MIT, Copyright (c) 2024 Vesuvius Challenge — `LICENSE` in this folder, which must stay with the code.

## What is here

Byte-identical to that commit (every file checked against the commit's git blob hashes, 579 files), except the three
files listed under "Changes":

| Path | From villa |
|---|---|
| `LICENSE` | `LICENSE` |
| `vesuvius/pyproject.toml`, `vesuvius/uv.lock`, `vesuvius/README.md`, `vesuvius/MANIFEST.in` | the package's build files and its locked dependency versions |
| `vesuvius/src/vesuvius/` | the whole package, except `examples/` (notebooks) |

Not copied: the rest of the monorepo, `vesuvius/tests/`, `vesuvius/docs/`, `vesuvius/src/vesuvius/examples/`.

`vesuvius/src/vesuvius/models/build/` (27 files: the official network builders, which load checkpoints A–E) was missing
from the repository until 2026-11-15: the root `.gitignore`'s `build/` rule kept it out of git, so only copies made
from disk had it. It was restored from the same commit (each file checked against the commit's blob hash), and
`.gitignore` now makes an exception for it.

## Changes

Per-pixel loss weights (2026-10-04), so the pixels drawn by hand can count more than the automatic labels. With the
option unset, or with 0 / 1 supervision, every result is the official one (tests/test_villa_weighted_loss.py).

| File | Change |
|---|---|
| `ink_detection/config.py` | `TrainingConfig.supervision_weight_unit` (optional, default None), read from the config key of the same name |
| `ink_detection/training/train.py` | `prepare_loss_inputs(..., supervision_weight_unit=u)`: in flat mode the ignore channel carries 1 - w, w = supervision value / u, for supervised pixels (1 where ignored); the training step passes the config's value |
| `ink_detection/training/losses.py` | `LabelSmoothedDCAndBCELoss`: the BCE term is the mean weighted by 1 - (ignore channel); Dice keeps the binary mask |

The pipeline writes the supervision mask with value 25 for weight 1 and 25 × w for the drawn marks
(`src/ink_iter/ink9um_finetune.py`, `SUPERVISION_UNIT`).

## How the pipeline uses it

`scripts/setup.sh` (step 6) builds `.venv-official` from `vesuvius/uv.lock` and installs this package into it
(`pip install -e villa/vesuvius`). Three parts of the pipeline run in that environment:

| Ours | Theirs |
|---|---|
| `src/ink_iter/ink9um_job.py` — A's fine-tune | `vesuvius.ink_detection.training.train` (the trainer), with the recipe `ink_detection/configs/aligned21_hybrid_3d2d.json` (`paths.official_recipe`) and the zarr writer of `ink_detection/preprocessing/prepare_9um_isotropic_input.py` |
| `src/ink_iter/ink9um_infer.py` — every 9 µm prediction | `vesuvius.ink_detection.inference.infer` |
| `consensus/src/ink_consensus/bank9.py` | the same inference code |

Where the fine-tune's training is decided:

| What | File |
|---|---|
| windows: every 256 × 256 px window on a 64 px grid (`patch_overlap` 0.25 of the window) that holds at least one supervised pixel | `ink_detection/data/patch_finding_default.py` (`find_segment_patches`) |
| batches: `fixed_scroll_prior_stratified` — each batch takes its windows from the sheets in turn (each sheet a physical segment), so every sheet gets the same number of windows; within a sheet, its windows in shuffled order without replacement | `ink_detection/training/samplers.py` (`FixedScrollPriorStratifiedBatchSampler`) |
| loss: BCE with label smoothing 0.5 (ink target 0.75, no ink 0.25) + Dice, both on the supervised pixels only | `ink_detection/training/losses.py`, recipe `loss` |
| optimisation, EMA, checkpoints | `ink_detection/training/train.py` |

## Updating

Fetch the new commit of ScrollPrize/villa, replace the files listed above with that commit's (without line-ending
conversion: `git -c core.autocrlf=false`), check them against the commit's blob hashes, and update the commit line here
and in `scripts/setup.sh` (step 6). Any change made to the code here is listed under "Changes".
