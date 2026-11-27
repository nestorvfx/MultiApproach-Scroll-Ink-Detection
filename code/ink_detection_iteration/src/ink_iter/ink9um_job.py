"""Fine-tune the 9 µm model with the official trainer (villa `vesuvius.ink_detection.training.train`, unchanged; the
repository's copy in villa/vesuvius/src/vesuvius/ink_detection/training/train.py, villa/VENDORED.md).

Runs in .venv-official (the official code's environment), NOT in the pipeline's: it imports only the standard
library, numpy, pillow, zarr and the official package. ink9um_finetune.py writes the job and calls

    .venv-official/bin/python ink9um_job.py <job.json>

    job.json: {"out_dir", "recipe", "init_checkpoint", "steps", "learning_rate", "warmup_steps", "batch_size",
               "ema_decay", "augmentation", "workers", "sample",
               "surfaces": [{"name", "render", "surface_layer", "ink_png", "supervision_png", "blank_png" (or null)}],
               optional: "optimizer", "weight_decay" (the approach's own, e.g. D's AdamW), "arch" (another network:
               r3d50 = approach D, built through ink9um_r3d.py's hooks, as ink9um_infer.py reads it),
               "depth_jitter" (default 2), "train_only" (parameter-name prefixes), "anchor" ({"method": "spd",
               "strength": λ}), "save_iterations" (more steps to keep a checkpoint at), "patch_size" (the window,
               when init_checkpoint is null and gives none), "kinetics_init" (arch r3d50 without an init checkpoint:
               the encoder from these Kinetics weights, as D was first trained), "hook" ({"path": a Python file,
               "options": {...}}: an experiment's own training hook, its install(job, cfg, out) called before the
               trainer runs, e.g. development/semisup/semisup_hook.py)}
    init_checkpoint null: the network starts from its own initialisation (development/train_from_base.py: D's base).
    "resume": true: init_checkpoint is a run's own checkpoint, continued as a whole (the official restore_training_state,
    not weights only) to `steps` in all; the schedule is the one of `steps` (a cosine that had reached 0 restarts at its
    value for the checkpoint's step).

- augmentation: an official preset (`spatial_only`, `default`, ...) or `curated`: the GPU graph the stored models were
  trained with (ink9um_augment.py, installed on the official `default` preset's slot).
- depth_jitter: the 17-layer window's random depth shift, ± this many layers (the recipe's 2); the segment then holds
  17 + 2 × depth_jitter layers.
- depth_warp: with `curated`, each window re-sampled along depth by a smooth offset field of up to ± this many layers
  (ink9um_depthwarp.py).
- geom_aug: with `curated`, approach D1's geometric, contact and ink augmentation before the graph (ink9um_geom_aug.py,
  vendored from ink9um_train): `default` = the mix D1 was trained with, or a JSON file / string over it
  (docs/METHOD.md §7.1).
- train_only: only the parameters whose names start with one of these prefixes train (`trainable_only`); the rest
  stay as loaded.
- anchor spd: Selective Projection Decay after every optimiser step (`selective_projection_decay`).
What the hooks did (trained parameters, SPD's counts) goes to <out_dir>/hooks.json.

Each surface becomes one official segment in <out_dir>/segments/<name>/, written with the official preparer's array
writer: surface-volume.zarr (the 17 + 2 × depth_jitter render layers centred on the surface; guard-blanked pixels zero),
<name>_inklabels.zarr (the label on the centre layer, 255) and <name>_supervision_mask.zarr (the centre layer: the
loss weight, job `supervision_weight_unit` per unit; villa/VENDORED.md "Changes"). The training
configuration is the official recipe with the window and network of the init checkpoint (its stored configuration),
and the datasets, the length, the optimisation (learning rate, warm-up, batch, the official weight average), the
augmentation preset and the output folder replaced; the model starts from
init_checkpoint's weights (weights_only: fresh optimizer and schedule). The run goes to <out_dir>/run/ (checkpoint
ckpt_<steps>.pth, holding the weight average, which the official inference prefers).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DEPTH_JITTER = 2                         # the recipe's: its 17-layer window shifts ± 2 in 21 slices, the label on the
                                         # centre one


def segment_depth(recipe: dict, jitter: int) -> int:
    """The segment's layers: the recipe's window (17) and ± jitter around it."""
    return int(recipe["flat_z_window_jitter"]["window_depth"]) + 2 * int(jitter)


def _png(path: str) -> np.ndarray:
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    return np.asarray(Image.open(path).convert("L"))


def _write(path: Path, vol: np.ndarray) -> None:
    from vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input import _create_target_array

    group, arr = _create_target_array(path, shape_zyx=tuple(int(v) for v in vol.shape))
    arr[:] = vol
    group.attrs.update({"written_by": "ink_detection_iteration ink9um_job.py"})


def build_segment(seg_dir: Path, s: dict, depth: int) -> None:
    import zarr

    render = zarr.open_array(s["render"], mode="r")
    k = int(round(s["surface_layer"]))
    lo = k - depth // 2
    if lo < 0 or lo + depth > render.shape[0]:
        raise ValueError(f"{s['name']}: layers {lo}..{lo + depth} outside the render's {render.shape[0]}")
    vol = np.asarray(render[lo:lo + depth])
    if s.get("blank_png"):
        vol[:, _png(s["blank_png"]) > 0] = 0
    d = seg_dir / s["name"]
    d.mkdir(parents=True, exist_ok=True)
    _write(d / "surface-volume.zarr", vol)
    for key, suffix in (("ink_png", "inklabels"), ("supervision_png", "supervision_mask")):
        plane = _png(s[key])
        if plane.shape != vol.shape[1:]:
            raise ValueError(f"{s['name']}: {suffix} {plane.shape} != render {vol.shape[1:]}")
        lab = np.zeros(vol.shape, np.uint8)               # the supervision keeps its values: the loss weights
        lab[depth // 2] = plane if suffix == "supervision_mask" else (plane > 0).astype(np.uint8) * 255
        _write(d / f"{s['name']}_{suffix}.zarr", lab)


SHAPE_KEYS = ("patch_size", "model_type", "model_config")   # the network the init checkpoint was trained as


def model_shape(checkpoint: str | None) -> dict:
    """The init checkpoint's window and network (its stored training configuration), so the recipe builds the network
    its weights fit (pipeline A: 17 × 256 × 256, one stage more than the recipe's 128 px); {} without the file."""
    if not checkpoint or not Path(checkpoint).exists():
        return {}
    import torch

    stored = torch.load(checkpoint, map_location="cpu", weights_only=False).get("config") or {}
    return {k: stored[k] for k in SHAPE_KEYS if k in stored}


def config(job: dict, seg_dir: Path, run_dir: Path) -> dict:
    cfg = json.loads(Path(job["recipe"]).read_text(encoding="utf-8"))
    cfg.update(model_shape(job["init_checkpoint"]))
    names = [s["name"] for s in job["surfaces"]]
    sample, steps = job["sample"], int(job["steps"])
    cfg["datasets"] = [{
        "segments_path": str(seg_dir), "volume_scale": 0, "segments": names,
        "surface_volume_paths": {n: str(seg_dir / n / "surface-volume.zarr") for n in names},
        "sampling_scroll": sample, "sampling_physical_segment_keys": {n: f"{sample}:{n}" for n in names},
        "sampling_representation_keys": {n: f"ink_iter_render:{n}" for n in names}}]
    batch = int(job.get("batch_size") or cfg["batch_size"])
    cfg["fixed_scroll_prior"] = {**cfg.get("fixed_scroll_prior", {}), "target_batch_counts": {sample: batch}}
    if job.get("seed") is not None:                     # the run's seed (default: the recipe's, 42)
        cfg["seed"] = int(job["seed"])
        cfg["fixed_scroll_prior"]["seed"] = int(job["seed"])
    if job.get("ema_decay"):
        cfg["ema"] = {"enabled": True, "decay": float(job["ema_decay"]), "start_step": 0, "update_every_steps": 1,
                      "validate": False, "save_in_checkpoint": True}
    if job.get("optimizer"):                             # the approach's own optimiser (D: AdamW)
        cfg["optimizer"] = job["optimizer"]
    if job.get("weight_decay") is not None:
        cfg["weight_decay"] = float(job["weight_decay"])
    jitter = int(job.get("depth_jitter", DEPTH_JITTER))
    if "flat_z_window_jitter" in cfg:
        cfg["flat_z_window_jitter"] = {**cfg["flat_z_window_jitter"], "max_offset": jitter}
    elif jitter != DEPTH_JITTER:
        raise ValueError(f"depth_jitter {jitter}: the recipe has no flat_z_window_jitter")
    preset = "default" if job["augmentation"] == "curated" else job["augmentation"]   # curated: its GPU graph
    cfg.update({                                                                       # takes the default's slot
        "batch_size": batch, "num_iterations": steps, "learning_rate": float(job["learning_rate"]),
        "warmup_steps": int(job["warmup_steps"]), "augmentation_preset": preset,
        "dataloader_workers": int(job["workers"]), "checkpoint": job["init_checkpoint"], "weights_only": True,
        "supervision_weight_unit": job.get("supervision_weight_unit"),
        "val_every": steps, "save_every": steps,
        "save_iterations": sorted({steps, *(int(s) for s in job.get("save_iterations") or [])}),
        "out_dir": str(run_dir), "patch_cache_filename": str(run_dir / "patch_cache.json"),
        "description": f"ink_detection_iteration: the 9 µm model fine-tuned on {sample}'s drawn labels "
                       f"({len(names)} sheets), from {job['init_checkpoint']}"})
    if not job["init_checkpoint"]:                       # trained from the network's own initialisation (D from the
        cfg.pop("checkpoint")                            # Kinetics encoder: job kinetics_init)
        cfg.pop("weights_only")
    elif job.get("resume"):                              # a whole run continued: weights, optimiser, schedule, weight
        cfg["weights_only"] = False                      # average and step from init_checkpoint, to `steps` in all
    if job.get("patch_size"):                            # the window when no checkpoint gives it (D: 17 x 256 x 256)
        cfg["patch_size"] = [int(v) for v in job["patch_size"]]
    return cfg


def start_from_checkpoint(train) -> None:
    """The official trainer copies its weight average (EMA) from the model *before* it loads a weights-only
    checkpoint (train.py), so the average starts from the network's random initialisation and keeps 0.99^steps of
    it: 5 % after 300 steps, in the weights the fine-tune is predicted with. Wrapped here, without changing the
    official code: the model and its average both start from the checkpoint — from its weight average when it holds
    one (an iteration's fine-tune: the weights its maps came from), else from its weights (pipeline A's model)."""
    original = train.restore_training_state

    def restore(model, optimizer, lr_scheduler, checkpoint, checkpoint_path, *, load_weights_only=False,
                ema_model=None):
        if not load_weights_only:
            return original(model, optimizer, lr_scheduler, checkpoint, checkpoint_path,
                            load_weights_only=False, ema_model=ema_model)
        ck = dict(checkpoint)
        if ck.get("ema_model"):
            ck["model"] = ck["ema_model"]
        out = original(model, optimizer, lr_scheduler, ck, checkpoint_path, load_weights_only=True,
                       ema_model=ema_model)
        if ema_model is not None:
            ema_model.load_state_dict(model.state_dict())
        return out

    train.restore_training_state = restore


def trainable_only(model, prefixes) -> list[str]:
    """Only the parameters whose names start with one of `prefixes` train (requires_grad); the others stay as loaded
    (no gradient, so neither the optimiser nor its weight decay touches them). The names kept."""
    kept = []
    for name, p in model.named_parameters():
        on = any(name.startswith(x) for x in prefixes)
        p.requires_grad_(on)
        if on:
            kept.append(name)
    if not kept:
        raise ValueError(f"train_only {list(prefixes)}: no parameter of the network starts with these")
    return kept


def selective_projection_decay(optimizer, params, strength: float) -> dict:
    """Selective Projection Decay (Tian, Huang & Kira, NeurIPS 2024, arXiv 2411.01713, Alg. 2) after every step of
    `optimizer`, per parameter tensor: with θ0 the weights at the first step (the loaded model), θ_prev before the step,
    θ̃ after it and g the step's gradient, when c = -g · (θ_prev - θ0) < 0 (the gradient does not point along the
    tensor's way away from θ0: an inconsistent loss reduction) the tensor is pulled back,
        θ ← θ̃ - λ r (θ̃ - θ0),   r = max(0, |θ̃ - θ0| - |θ_prev - θ0|) / |θ̃ - θ0|;
    λ = 1 keeps its distance from θ0 where it was, λ > 1 shrinks it; otherwise the step stands. The paper uses
    λ 1.4 (ImageNet), 2.2 (Pascal segmentation). Replaces optimizer.step in place, as a bound method (torch's LR
    scheduler wraps it through __func__; a step the AMP scaler skips is never called); returns its running counts
    (steps; tensor-steps checked, pulled back)."""
    import types

    import torch

    params = [p for p in params if p.requires_grad]
    start: dict = {}
    counts = {"steps": 0, "checked": 0, "pulled_back": 0}
    inner = optimizer.step

    def step(_self, *args, **kwargs):
        with torch.no_grad():
            if not start:                                     # the first step: the loaded weights
                start.update({p: p.detach().clone() for p in params})
            live = [p for p in params if p.grad is not None]
            prev = [p.detach().clone() for p in live]
            cond = [-(p.grad.float() * (q.float() - start[p].float())).sum() for p, q in zip(live, prev)]
        out = inner(*args, **kwargs)
        with torch.no_grad():
            pulled = torch.zeros((), device=live[0].device if live else "cpu")
            for p, q, c in zip(live, prev, cond):
                d = p - start[p]
                now = d.float().norm()
                before = (q - start[p]).float().norm()
                r = torch.where(now > 0, torch.clamp(now - before, min=0) / torch.clamp(now, min=1e-12),
                                torch.zeros_like(now))
                on = (c < 0) & (r > 0)
                p.sub_(d * (float(strength) * r * on).to(p.dtype))
                pulled = pulled + on.float()
            counts["pulled_back"] += int(pulled.item())      # one sync per step
            counts["checked"] += len(live)
            counts["steps"] += 1
        return out

    optimizer.step = types.MethodType(step, optimizer)
    return counts


def install_optimizer_hooks(job: dict) -> dict:
    """train_only and anchor: the official trainer creates its optimiser through
    optimizers.create_training_optimizer (imported when train.main runs), wrapped here without changing the official
    code. Returns what they did (filled in during the run)."""
    only, anchor = job.get("train_only"), job.get("anchor")
    info: dict = {}
    if not only and not anchor:
        return info
    import vesuvius.ink_detection.training.optimizers as O

    original = O.create_training_optimizer

    def create(model, config):
        if only:
            kept = trainable_only(model, only)
            info["train_only"] = list(only)
            info["trained_tensors"] = len(kept)
            info["trained_parameters"] = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            info["all_parameters"] = int(sum(p.numel() for p in model.parameters()))
        optimizer = original(model, config)
        if anchor:
            if anchor.get("method") != "spd":
                raise ValueError(f"unknown anchor {anchor!r}")
            info["anchor"] = dict(anchor)
            info["spd"] = selective_projection_decay(optimizer, model.parameters(), float(anchor["strength"]))
        return optimizer

    O.create_training_optimizer = create
    return info


def install_augmentation(job: dict, cfg: dict) -> None:
    """augmentation `curated`: the GPU graph the stored models were trained with (ink9um_augment.py) on the official
    `default` preset's slot, seeded from the run's seed as ink9um_train seeds it. With `geom_aug` (a spec: `default`
    = approach D1's mix, or JSON), approach D1's geometric, contact and ink augmentations run first on every batch
    (ink9um_geom_aug.py, installed class-level on the graph's GpuAugment)."""
    warp = float(job.get("depth_warp") or 0)
    geom = job.get("geom_aug")
    if job["augmentation"] != "curated":
        if warp:
            raise ValueError("depth_warp runs with the curated augmentation (its GPU graph)")
        if geom:
            raise ValueError("geom_aug runs with the curated augmentation (its GPU graph)")
        return
    import ink9um_augment

    if warp:                                             # the depth warp first (ink9um_depthwarp.py)
        import ink9um_depthwarp

        ink9um_augment.GpuAugment = ink9um_depthwarp.depth_warp_class(ink9um_augment.GpuAugment, warp)
    ink9um_augment.install(patch_size=cfg["patch_size"], seed=int(cfg.get("seed", 0)) * 1000003 + 17)
    if geom:                                             # D1's augmentations, on the graph's class (and instance)
        import ink9um_geom_aug

        ink9um_geom_aug.install(ink9um_augment.GpuAugment, geom)


def main(job_path: str) -> int:
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    out = Path(job["out_dir"])
    seg_dir, run_dir = out / "segments", out / "run"
    depth = segment_depth(json.loads(Path(job["recipe"]).read_text(encoding="utf-8")),
                          int(job.get("depth_jitter", DEPTH_JITTER)))
    for s in job["surfaces"]:
        build_segment(seg_dir, s, depth)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = config(job, seg_dir, run_dir)
    cfg_path = out / "train_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if job.get("arch"):                                  # another network (D: r3d50): its hooks build it
        import os

        import ink9um_r3d as r3d

        os.environ[r3d.ENV] = job["arch"]
        os.environ.setdefault(r3d.CHECKPOINT_ENV, "1")   # activation checkpointing: the same gradients, 16 windows of
        if job.get("kinetics_init"):                     # the 1667 network in a 24 GB card; without an init
            os.environ[r3d.KINETICS_ENV] = job["kinetics_init"]   # checkpoint, the encoder from the Kinetics weights
        r3d.install()
    install_augmentation(job, cfg)
    hooks = install_optimizer_hooks(job)
    from vesuvius.ink_detection.training import train

    if job.get("arch"):
        r3d.skip_he_init(train)
    start_from_checkpoint(train)
    if job.get("hook"):                                  # an experiment's hook, imported by name from its folder (so
        import importlib                                 # spawned data workers can unpickle what it defines)

        hook = Path(job["hook"]["path"])
        sys.path.insert(0, str(hook.parent))
        importlib.import_module(hook.stem).install(job, cfg, out)
    code = int(train.main([str(cfg_path)]) or 0)
    if hooks:
        (out / "hooks.json").write_text(json.dumps(hooks, indent=1), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
