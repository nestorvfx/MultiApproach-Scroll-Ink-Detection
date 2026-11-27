"""Re-run a fine-tune exactly as it was made, from its own job.json (2026-10-25: "is it properly documented
the learning rate used so that we know actually how to get to the same thing if someone wants to recreate it?").

Every fine-tune's run folder (state.json fine_tunes[<approach>]["run"]; report.md names it) holds job.json: the
labels it trained on as image files (the run's labels/<sheet>/ink.png and supervision.png, the drawn pixels' weight in
the supervision values), the start checkpoint, the steps, batch, learning rate, warm-up, optimiser, weight decay,
weight average, augmentation, depth jitter and seed. This repeats it into another folder with the official trainer
(ink9um_job.py), independent of today's config defaults and drawings. The same settings and inputs; the GPU's
non-deterministic kernels make the weights close, not bit-identical.

usage: python development/rerun_job.py <run folder> [--out <new folder>] [--dry-run]
       (on Windows: source scripts/env_windows.sh; "$INK_PY" development/rerun_job.py ...)
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from ink_iter import paths
from ink_iter.log import log


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("run"); a.add_argument("--out", default=None); a.add_argument("--dry-run", action="store_true")
    o = a.parse_args()
    run = Path(o.run).resolve()
    job = json.loads((run / "job.json").read_text(encoding="utf-8"))
    missing = [p for p in [job["init_checkpoint"]] + [x for s in job["surfaces"] for x in
               (s["render"], s["ink_png"], s["supervision_png"]) + ((s["blank_png"],) if s.get("blank_png") else ())]
               if not Path(p).exists()]
    if missing:
        raise SystemExit(f"inputs missing (fetch them first): {missing}")
    out = Path(o.out).resolve() if o.out else run.with_name(run.name + "_rerun")
    if out.exists():
        raise SystemExit(f"{out} exists")
    log(f"{run.name}: {job['steps']} steps of {job['batch_size']}, learning rate {job['learning_rate']:g}, warm-up "
        f"{job['warmup_steps']}, {job.get('optimizer', 'sgd (the recipe)')}, weight decay "
        f"{job.get('weight_decay', 'the recipe')}, weight average {job['ema_decay']}, seed {job.get('seed')}, "
        f"{len(job['surfaces'])} sheets -> {out}")
    if o.dry_run:
        return 0
    out.mkdir(parents=True)
    job["out_dir"] = str(out)
    (out / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    with open(out / "train.log", "w", encoding="utf-8") as fh:
        r = subprocess.run([str(paths.official_python()), str(Path(paths.__file__).with_name("ink9um_job.py")),
                            str(out / "job.json")], stdout=fh, stderr=subprocess.STDOUT)
    ck = out / "run" / f"ckpt_{int(job['steps']):06d}.pth"
    log(f"exit {r.returncode}; {'-> ' + str(ck) if ck.exists() else 'no checkpoint: see ' + str(out / 'train.log')}")
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
