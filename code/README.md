# Code

The code as run, in its latest version, laid out as on the GPU machines (`/workspace/vesuvius/...`), so the scripts'
relative paths work unchanged. How to run it: [`../RUNBOOK.md`](../RUNBOOK.md).

| Path | What | Used for |
|---|---|---|
| `ink_detection_iteration/` | the iterative ink-detection pipeline `ink_iter` (`src/ink_iter/`, CLI `ink-iter`): render, the approaches and their rules, test-time views, labels, fine-tuning (D1's augmentation included: `ink9um_geom_aug.py`), the inference engine `ink9um_infer.py`; its defaults (`config/iteration.yaml`); setup and environment scripts (`scripts/setup.sh`, `env.sh`, `env_windows.sh` with `env_windows_conda.yml`, `deploy.sh`, `custom_sample.py`, `sync.py`, `vc3d_ink_overlay.py`); `docker/`; synthetic tests (`tests/`) | reading any sheet, the PHerc0211 iterations ([`../fine_tuning/`](../fine_tuning/README.md)) |
| `ink_detection_iteration/development/` | the tools run beside the CLI: `add_fine_tune.py`, `grid_diff_marks.py`, `tta_grid_marks.py`, `tta_labels_set.py`, `crop_sheet.py`, `read_both_orders.py`, `replay_fine_tune.py`, `rerun_job.py`, `export_weights.py` | named by the iteration records |
| `ink_detection_iteration/villa/` | ScrollPrize/villa's `vesuvius` package at commit 542c6dea (MIT; `VENDORED.md`: what is copied and the three changed files) | the official trainer and inference, in `.venv-official` |
| `ink_detection/ink9um_train/` | the training of A, B, D and D1 on the official recipe (`src/ink9um_train/`, CLI `ink9um`: data, augmentation, D1's `geom_aug.py` and `overlap.py`, the r3d50 network `r3d.py`, the held-out scoring); `configs/`, `scripts/`, `tests/` | [`../training/`](../training/README.md) |
| `ink_detection/ink9um_train/experiments/` | the evaluations and selections as run, each with its README (the study), scripts and results: `all1_refit` (A, B), `all1_r3d50_geom` and `d1_eval` (D1), `contact_flatten_aug` (D1's augmentation), `tta20`, `tta_more`, `tta_wide`, `approach_g` (readings and combinations), `ensemble_labels` (E), `depth_search`, `finetune_on_e`, `prod1_w256` (the window choice) | the records of [`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md) |
| `ink_detection/ink256_pretraining/` | C's masked-reconstruction pretraining and training (`src/ink256_pretrain/`, CLI `ink256pt`; `configs/` with the 41 volumes; `docs/METHOD.md`; `scripts/`; `tests/`) | [`../training/`](../training/README.md) §3 |
| `ink_detection/ink_train/` | `pyproject.toml` + `uv.lock` | the pinned versions `ink_detection_iteration/scripts/setup.sh` installs into `.venv` |

Changes from the code as run, for the release (nothing a recorded number depends on):
- `ink_detection_iteration`: D1's configuration entry is the delivered one
  ([`../models/D1_ink9um_all1-r3d50-geom/approach.yaml`](../models/D1_ink9um_all1-r3d50-geom/approach.yaml)), marked
  `optional: true` (`approaches.approach_list`: out of the default grid, read on a sample whose `pipeline.yaml` names it;
  a test for it); `scripts/setup.sh` fetches the models from the public release; `scripts/env_windows.sh` takes the
  active conda environment's Python.
- `ink_detection/ink9um_train`: its two label-policy tests skip without the official `vesuvius` package, as its other
  such tests do.
- Comments, docstrings and help texts: working-history attributions and machine names removed; the repositories the
  tools read from or write to are environment variables (`INK9UM_MODEL_REPO`, `INK9UM_DATA_REPO`,
  `INK9UM_FRAGMENT_REPO`, `INK_SHEETS_REPO`), no default.

**The development records** are in their folders: the pipeline's [`docs/METHOD.md`](ink_detection_iteration/docs/METHOD.md)
and [`docs/METRICS.md`](ink_detection_iteration/docs/METRICS.md), the training package's
[`README.md`](ink_detection/ink9um_train/README.md) and each experiment's `README.md` (the study as run: its plan, method,
times and results), C's [`README.md`](ink_detection/ink256_pretraining/README.md) and `docs/` (`RESULTS.md`,
`EVALUATION_PLAN.md`, `DATA_SOURCES.md`, `METHOD.md`). Each gives the numbers of its own protocol and date; the
release's summary on one protocol is [`../SUPPLEMENTARY.md`](../SUPPLEMENTARY.md). D's selection reports are in
`../models/D_ink9um_all1-r3d50/reports/`.

**Tests** (no GPU; each package in its own environment): `ink_detection_iteration` `PYTHONPATH=src python -m pytest
tests`: 91 passed, 2 skipped; `ink_detection/ink9um_train`: 74 passed, 7 skipped (the official `vesuvius` package, which
its `scripts/setup.sh` installs, runs the skipped ones); `ink_detection/ink256_pretraining`: 8 passed.

Not here: tokens (passed as environment variables, never in code). The weights are in the Hugging Face model
repository (`models/`; the PHerc0211 fine-tunes in `pherc0211/iteration_1/fine_tune_runs/`).
