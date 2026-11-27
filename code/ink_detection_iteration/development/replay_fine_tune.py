"""Replay one recorded fine-tune (e.g. PHerc0211's iteration 1) on another machine, from exactly the arrays it trained on.

Every fine-tune kept its job (`fine_tune_runs/<run>/job.json`: the recipe, the start weights, steps, batch, learning
rate, warm-up, EMA, augmentation, seed, and per training sheet its render and its ink / supervision PNGs). The PNGs
are in `fine_tune_runs/<run>/labels/<sheet>/`. This script writes a copy of the job with this machine's paths and
prints the command that runs it with the official trainer (`src/ink_iter/ink9um_job.py`, in .venv-official), exactly
as `ink-iter next` / `development/add_fine_tune.py` ran it. It changes no setting of the job.

    python development/replay_fine_tune.py <recorded job.json> --out-dir runs/replay/<run> \
        --recipe villa/vesuvius/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json \
        --init <the start checkpoint: the stored model, e.g. $INK_MODELS/ink9um_all1-p128/ckpt_035000.pth> \
        --renders data/renders/PHerc0211 \
        --labels <this repository>/pherc0211/iteration_1/fine_tune_runs/<run>/labels
    then run the printed command (a 24 GB GPU for batch 16; the batch-8 jobs fit 6 GB).

GPU training is not bit-for-bit repeatable: a replay gives the same run up to that noise, not the same checksum.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("job")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--recipe", required=True)
    a.add_argument("--init", required=True, help="the start checkpoint (the recorded job's init_checkpoint, here)")
    a.add_argument("--renders", required=True, help="the folder holding <sheet>/surface.zarr on this machine")
    a.add_argument("--labels", required=True, help="the folder holding <sheet>/ink.png and supervision.png")
    a.add_argument("--official-python", default=".venv-official/bin/python")
    o = a.parse_args()

    job = json.loads(Path(o.job).read_text(encoding="utf-8"))
    out = Path(o.out_dir).resolve()
    labels, renders = Path(o.labels).resolve(), Path(o.renders).resolve()
    for p in (o.recipe, o.init):
        if not Path(p).exists():
            raise SystemExit(f"{p} does not exist")
    recorded = {"out_dir": job["out_dir"], "init_checkpoint": job["init_checkpoint"], "recipe": job["recipe"]}
    job["out_dir"] = str(out)
    job["recipe"] = str(Path(o.recipe).resolve())
    job["init_checkpoint"] = str(Path(o.init).resolve())
    for s in job["surfaces"]:
        r = renders / s["name"] / "surface.zarr"
        if not r.exists():
            raise SystemExit(f"{r} does not exist (`ink-iter render` makes it)")
        s["render"] = str(r)
        for f in ("ink.png", "supervision.png"):
            if not (labels / s["name"] / f).is_file():
                raise SystemExit(f"{labels / s['name'] / f} is missing")
        s["ink_png"] = str(labels / s["name"] / "ink.png")
        s["supervision_png"] = str(labels / s["name"] / "supervision.png")
    job["replayed_from"] = recorded
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "job.json"
    dst.write_text(json.dumps(job, indent=1), encoding="utf-8")
    here = Path(__file__).resolve().parents[1]
    print(f"wrote {dst} ({len(job['surfaces'])} sheets, steps {job['steps']}, batch {job['batch_size']}, lr "
          f"{job['learning_rate']}, resume {bool(job.get('resume'))}, seed {job.get('seed')})")
    print(f"run:  {o.official_python} {here / 'src' / 'ink_iter' / 'ink9um_job.py'} {dst} > {out / 'train.log'} 2>&1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
