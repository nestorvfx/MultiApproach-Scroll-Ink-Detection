"""The contact / flattening augmentation in the iteration pipeline's fine-tune jobs (ink_detection_iteration
src/ink_iter/ink9um_job.py), for short runs on any box that has that pipeline:

    "augmentation": "curated",
    "hook": {"path": "<this file>", "options": {"spec": "default", "src": "<ink9um_train>/src"}}

`spec` is geom_aug's (default / a JSON file / a JSON string); `src` defaults to this repository's ink9um_train/src. The
patch is on the iteration pipeline's copy of the curated graph (ink9um_augment.GpuAugment), class-level, so the
instance ink9um_job made before this hook runs gets it. Writes <out_dir>/geom_aug.json (the parameters used)."""
import json
import sys
from pathlib import Path


def install(job: dict, cfg: dict, out) -> None:
    opts = (job.get("hook") or {}).get("options") or {}
    src = opts.get("src") or str(Path(__file__).resolve().parents[2] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    if job.get("augmentation") != "curated":
        raise ValueError("hook_finetune: the geometric augmentation runs before the curated graph (augmentation: curated)")
    import ink9um_augment

    from ink9um_train import geom_aug

    used = geom_aug.install(ink9um_augment.GpuAugment, opts.get("spec", "default"))
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "geom_aug.json").write_text(json.dumps(used, indent=1))
