"""Stage `fine-tune`: one approach's 9 µm model (A by default; `next --model`) fine-tuned on the labels (`next`,
`experiment`; docs/METHOD.md §7).

- Start: the weights given (`next --from`: the approach's stored model, or an earlier fine-tune of it), weights only
  (a fresh optimizer and schedule); the weight average starts from them too (ink9um_job.start_from_checkpoint).
- Recipe: the official trainer and recipe (the one the model was trained with), fine-tuned gently: SGD at
  ink9um.finetune_learning_rate (1/5 of the recipe's peak, since 2026-10-25; 1/100 before) after a warm-up of
  max(ink9um.finetune_warmup_steps, ink9um.finetune_warmup_fraction x the run's steps), cosine to 0; batch
  ink9um.finetune_batch_size; the official weight average (EMA, ink9um.finetune_ema_decay), which the official
  inference predicts with; the recipe's loss (BCE with label smoothing 0.5 + Dice) on the checkpoint's windows
  (pipeline A: 17 × 256 × 256); the augmentation of ink9um.finetune_augmentation (default the official `spatial_only`:
  in-plane flips and 90° turns, the depth order kept; `curated`: the graph the stored models were trained with), the
  window shifted ± ink9um.finetune_depth_jitter layers in depth. Optional (finetune_options; `experiment` options):
  only some layers train (ink9um.finetune_train_only, e.g. `stem`), and Selective Projection Decay keeps the weights
  near the start (ink9um.finetune_anchor: spd, finetune_anchor_strength λ; ink9um_job.selective_projection_decay).
- Data: the labels of labels.py (`experiment`: those of its --labels), on the training sheets: each labelled sheet's
  render, its 21 layers around the surface, as one official segment (ink9um_job.py). When ink is more than
  ink9um.finetune_max_ink_share of the supervised pixels, automatic ink pixels leave the loss until it is that share:
  the model's output level follows the ink share it is trained on (the automatic no ink comes at no_ink_ratio = 3
  times the ink, i.e. 25 %; red marks and the letter boxes come on top). The least certain automatic ink leaves first
  (its certainty, from compile_all). Your drawn ink and no ink never leave: a sheet whose drawn ink alone is above the
  share keeps all of it, and its share is logged and recorded (summary `ink_share`).
- Your marks first: every pixel you drew (green, blue, red, a whole letter's box) weighs ink9um.finetune_drawn_weight
  times an automatic label in the loss's BCE term (`next/experiment --drawn-weight` for one run). The weight rides in
  the supervision mask (SUPERVISION_UNIT per unit of weight) and the trainer reads it with `supervision_weight_unit`
  (villa/VENDORED.md, "Changes").
- It runs in .venv-official (ink9um_job.py); the run is kept in runs/<sample>/<tag>/ (tag: iter_NN_ink9um).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from ink_iter import archive, config, guard, images, paths
from ink_iter.log import log


DRAWN = 2.0                      # compile_all's priority of every pixel you drew: never capped, weighted in the loss
SUPERVISION_UNIT = 25            # supervision mask value of loss weight 1 (uint8: weights up to 10.2)
STEM = {"hybrid": ["depth_fusion."],                                   # A, B, C: the 3-D stem before the 2-D U-Net
        "r3d50": ["backbone.conv1.", "backbone.bn1.", "backbone.layer1."]}   # D: the 3-D encoder's first stage
OPTIONS = ("augmentation", "depth_jitter", "depth_warp", "geom_aug", "anchor", "anchor_strength", "train_only",
           "learning_rate", "optimizer", "weight_decay", "ema_decay", "warmup_steps")
GEOM_OFF = (None, False, "", "off", "none", "0")    # finetune_geom_aug values that turn it off (YAML reads off as false)


def finetune_options(options: dict | None, ap: dict | None) -> dict:
    """This run's training options: `options` (experiment --augmentation, --depth-jitter, --geom-aug, --anchor,
    --anchor-strength, --train-only, --lr, --optimizer, --weight-decay, --ema-decay) over config ink9um.finetune_* (and the
    approach's own `finetune`: optimiser, learning rate, weight decay, augmentation, geom_aug; none: the recipe's SGD
    and weight decay, the configured augmentation).
    train_only "stem" names the approach's first 3-D layers (STEM), else a comma list of parameter-name prefixes."""
    c = config.section("ink9um")
    o = {k: v for k, v in (options or {}).items() if v is not None}
    unknown = set(o) - set(OPTIONS)
    if unknown:
        raise ValueError(f"unknown fine-tune options {sorted(unknown)}")
    own = (ap or {}).get("finetune") or {}
    out = {"augmentation": o.get("augmentation", own.get("augmentation", c["finetune_augmentation"])),
           "depth_jitter": int(o.get("depth_jitter", c.get("finetune_depth_jitter", 2))),
           "depth_warp": float(o.get("depth_warp", c.get("finetune_depth_warp", 0)) or 0),
           "geom_aug": o.get("geom_aug", own.get("geom_aug", c.get("finetune_geom_aug"))),
           "anchor": o.get("anchor", c.get("finetune_anchor")) or None,
           "anchor_strength": float(o.get("anchor_strength", c.get("finetune_anchor_strength", 1.0))),
           "learning_rate": float(o.get("learning_rate", own.get("learning_rate", c["finetune_learning_rate"]))),
           "optimizer": o.get("optimizer", own.get("optimizer")),
           "weight_decay": o.get("weight_decay", own.get("weight_decay")),
           "ema_decay": float(o.get("ema_decay", c["finetune_ema_decay"])),
           "warmup_steps": int(o["warmup_steps"]) if o.get("warmup_steps") is not None else None}   # None: the rule
    if not 0 < out["ema_decay"] < 1:
        raise ValueError(f"ema_decay must be in (0, 1), got {out['ema_decay']}")
    if out["optimizer"] not in (None, "sgd", "adamw"):
        raise ValueError(f"optimizer must be sgd or adamw, got {out['optimizer']!r}")
    if out["weight_decay"] is not None:
        out["weight_decay"] = float(out["weight_decay"])
    if out["anchor"] in ("none", "off"):
        out["anchor"] = None
    if out["anchor"] not in (None, "spd"):
        raise ValueError(f"anchor must be none or spd, got {out['anchor']!r}")
    only = o.get("train_only", c.get("finetune_train_only"))
    if isinstance(only, str):
        only = STEM["r3d50" if (ap or {}).get("arch") == "r3d50" else "hybrid"] if only == "stem" else \
            [x.strip() for x in only.split(",") if x.strip()]
    out["train_only"] = list(only) if only else None
    if not 0 <= out["depth_jitter"] <= 8:
        raise ValueError(f"depth_jitter must be 0-8 layers (the render holds 16 on each side), got {out['depth_jitter']}")
    if out["depth_warp"] and out["augmentation"] != "curated":
        raise ValueError("depth_warp runs with augmentation curated (its GPU graph)")
    if not 0 <= out["depth_warp"] <= 8:
        raise ValueError(f"depth_warp must be 0-8 layers, got {out['depth_warp']}")
    if out["geom_aug"] in GEOM_OFF:                        # approach D1's geometric / contact / ink augmentations
        out["geom_aug"] = None
    elif out["augmentation"] != "curated":
        raise ValueError("geom_aug runs on augmentation curated (its GPU graph; D1 was trained with both)")
    else:
        out["geom_aug"] = str(out["geom_aug"])
    return out


def smaller_batch(steps: int, batch: int | None, ap: dict | None,
                  lr: float | None = None) -> tuple[int, dict | None, dict | None]:
    """The same windows at a smaller batch (a small GPU: 8 on a 6 GB GPU): `steps` at the recipe's batch (config
    ink9um.finetune_batch_size, 16) become steps x 16 / batch; the learning rate is scaled for the smaller batch (SGD
    linearly, Goyal et al. 2017: x batch / 16; AdamW by the square root, Malladi et al. 2022: x sqrt(batch / 16)); the
    weight average's decay and the warm-up are kept over the same windows (decay^(batch / 16), warm-up x 16 / batch):
    roughly the same run, not bit-for-bit. Sets config ink9um.finetune_batch_size / finetune_warmup_steps for this
    process (run reads them; the recipe's values are kept, so every approach of one `next` scales from them).
    `lr`: this run's learning rate at the recipe's batch instead of the approach's default (add_fine_tune --lr).
    Returns (steps, run's options, the record for state.json); (steps, None, None) at the recipe's batch."""
    c9 = config.load()["ink9um"]
    recipe = int(c9.setdefault("_recipe_batch_size", c9["finetune_batch_size"]))
    warm = int(c9.setdefault("_recipe_warmup_steps", c9["finetune_warmup_steps"]))
    c9["finetune_batch_size"], c9["finetune_warmup_steps"] = recipe, warm
    if not batch or int(batch) == recipe:
        return int(steps), ({"learning_rate": float(lr)} if lr else None), None
    f = recipe / int(batch)
    own = finetune_options({"learning_rate": lr} if lr else None, ap)
    adamw = own["optimizer"] == "adamw"
    options = {"learning_rate": own["learning_rate"] / (f ** 0.5 if adamw else f), "ema_decay": own["ema_decay"] ** (1 / f)}
    rec = {"recipe_batch": recipe, "recipe_steps": int(steps), "batch": int(batch), "steps": int(round(steps * f)),
           "recipe_learning_rate": own["learning_rate"], "learning_rate": options["learning_rate"], "learning_rate_rule": "square root (AdamW)" if adamw
           else "linear (SGD)", "ema_decay": round(options["ema_decay"], 6), "warmup_steps": int(round(warm * f))}
    c9["finetune_batch_size"], c9["finetune_warmup_steps"] = int(batch), rec["warmup_steps"]
    log(f"{(ap or {}).get('label', 'A')}: batch {batch} instead of {recipe}: {rec['steps']} steps (the windows of "
        f"{steps} x {recipe}), learning rate {options['learning_rate']:.3g} ({rec['learning_rate_rule']}), weight "
        f"average {options['ema_decay']:.5f}, warm-up {rec['warmup_steps']} steps")
    return rec["steps"], options, rec


def supervision_values(sup: np.ndarray, drawn: np.ndarray, weight: float) -> np.ndarray:
    """The supervision mask as the trainer reads it (uint8): 0 = ignored, SUPERVISION_UNIT = weight 1, your marks
    round(SUPERVISION_UNIT * weight)."""
    if not 0 < weight <= 255 / SUPERVISION_UNIT:
        raise ValueError(f"the drawn weight must be in (0, {255 / SUPERVISION_UNIT:.1f}], got {weight}")
    out = np.where(sup, SUPERVISION_UNIT, 0).astype(np.uint8)
    out[sup & drawn] = int(round(SUPERVISION_UNIT * weight))
    return out


def cap_ink_share(lab: np.ndarray, sup: np.ndarray, share: float, seed: int = 0,
                  priority: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """The supervision with ink pixels removed until ink is at most `share` of it; and how many were removed. `lab` > 0 =
    ink, `sup` > 0 = supervised. With `priority` (compile_all: DRAWN for your drawn ink, A's certainty for automatic
    ink) the least certain automatic ink goes first and drawn ink never: when the drawn ink alone is above the share,
    all of it stays (and every automatic ink pixel leaves). Without it, at random (fixed seed). No ink never leaves."""
    sup = sup > 0
    ink = (lab > 0) & sup
    n_ink, n_sup = int(ink.sum()), int(sup.sum())
    if not share or not n_ink or n_ink <= share * n_sup:
        return sup, 0
    keep = int(share / (1 - share) * (n_sup - n_ink))
    idx = np.flatnonzero(ink)
    rng = np.random.default_rng(seed)
    if priority is None:
        drop = rng.choice(idx, size=n_ink - keep, replace=False)
    else:
        order = np.lexsort((rng.random(idx.size), priority.ravel()[idx]))     # by priority, ties at random
        drop = idx[order[:n_ink - keep]]
        drop = drop[priority.ravel()[drop] < DRAWN]                            # your drawn ink stays
    out = sup.copy()
    out.flat[drop] = False
    return out, int(drop.size)


def run(sc: archive.Scroll, state: dict, labels: dict, k: int, steps: int, tag: str | None = None,
        init: Path | None = None, keep: dict | None = None, drawn_weight: float | None = None,
        ap: dict | None = None, max_ink_share: float | None = None, options: dict | None = None,
        resume: bool = False, save_steps: list[int] | None = None, extra_surfaces: list[dict] | None = None,
        job_extra: dict | None = None) -> dict:
    """Train the 9 µm model k on `labels` ({sheet name: (ink, supervision)}) from `init` (default: pipeline A's stored
    model; iteration.model_checkpoint), your marks (keep: compile_all's priority maps) weighted `drawn_weight` (default
    config ink9um.finetune_drawn_weight); returns its summary for state.json. `ap`: the approach (approaches.approach):
    its network (`arch`, e.g. D's r3d50) and its own optimiser (`finetune`: optimizer, learning_rate, weight_decay;
    config references) replace A's. `max_ink_share`: this run's ink-share cap (default config
    ink9um.finetune_max_ink_share; 0 = off: every label trains, whatever its share). `options`: this run's
    augmentation, depth jitter, anchor, trained layers and learning rate (finetune_options). `resume`: `init` is a
    fine-tune's own checkpoint, continued as a whole (weights, optimiser, schedule, weight average, step) to `steps` in
    all (ink9um_job "resume"; the schedule is the cosine of `steps`). `save_steps`: earlier steps of this run to keep
    a checkpoint at too (run/ckpt_<step>.pth, with the weight average; the summary's `checkpoints`), e.g.
    "the 4K checkpoint of that 6K run": mid-schedule, the learning rate not yet at 0. `job_extra`: more keys of the
    job (ink9um_job.py), e.g. an experiment's training "hook"."""
    from ink_iter.approaches import ink9um_checkpoint, stored_checkpoint

    c = config.section("ink9um")
    tag = tag or f"iter_{k:02d}_ink9um"
    out = paths.runs(sc.sample, tag)
    if out.exists():
        shutil.rmtree(out)
    surfaces = []
    sup_px = ink_px = removed = drawn_px = 0
    max_share = float(max_ink_share if max_ink_share is not None else c["finetune_max_ink_share"])
    weight = float(drawn_weight if drawn_weight is not None else c["finetune_drawn_weight"])
    shares, loss_share = {}, {}
    for i, (name, (lab, sup)) in enumerate(labels.items()):
        sheet = sc.sheet(name)
        rd = paths.data("renders", sc.sample, name)
        rec = json.loads((rd / "render.json").read_text())
        pr = (keep or {}).get(name)
        sup, dropped = cap_ink_share(lab, sup, max_share, seed=i, priority=pr)
        drawn = sup & (pr >= DRAWN) if pr is not None else np.zeros(sup.shape, bool)
        shares[sheet.short] = round(float(((lab > 0) & sup).sum()) / max(1, int(sup.sum())), 3)
        if drawn.any():
            loss_share[sheet.short] = round(weight * drawn.sum() / (sup.sum() + (weight - 1) * drawn.sum()), 3)
        drawn_px += int(drawn.sum())
        if max_share and shares[sheet.short] > max_share + 1e-3:
            log(f"{sheet.short}: ink is {shares[sheet.short]:.0%} of the supervision (above {max_share:.0%}): your drawn "
                f"ink alone is more than that and all of it stays; paint red near it to bring the share down")
        d = out / "labels" / name
        images.save_gray(d / "ink.png", ((lab > 0) & sup).astype(np.uint8) * 255)
        images.save_gray(d / "supervision.png", supervision_values(sup, drawn, weight))
        blank = guard.blank_mask(sc.sample, sheet) if paths.data("guard", sc.sample, f"{name}.png").exists() else None
        if blank is not None and blank.any():
            images.save_gray(d / "blank.png", blank.astype(np.uint8) * 255)
        surfaces.append({"name": name, "render": str(rd / "surface.zarr"), "surface_layer": rec["surface_layer"],
                         "ink_png": str(d / "ink.png"), "supervision_png": str(d / "supervision.png"),
                         "blank_png": str(d / "blank.png") if (d / "blank.png").exists() else None})
        sup_px += int(sup.sum())
        ink_px += int(((lab > 0) & sup).sum())
        removed += dropped
    surfaces += list(extra_surfaces or [])                      # e.g. depth-reversed negatives (lr_experiment)
    init = Path(init) if init else (stored_checkpoint(ap) if ap else ink9um_checkpoint())
    own = (ap or {}).get("finetune") or {}
    opt = finetune_options(options, ap)
    lr = opt["learning_rate"]
    warm = opt["warmup_steps"] or max(int(c["finetune_warmup_steps"]),         # --warmup-steps, else the rule
                                      int(round(float(c.get("finetune_warmup_fraction") or 0) * int(steps))))
    job = {"out_dir": str(out), "recipe": str(paths.official_recipe()), "init_checkpoint": str(init), "steps": int(steps),
           **({"resume": True} if resume else {}),
           "learning_rate": lr, "warmup_steps": warm,
           **({"optimizer": opt["optimizer"]} if opt["optimizer"] else {}),
           **({"weight_decay": opt["weight_decay"]} if opt["weight_decay"] is not None else {}),
           **({"arch": ap["arch"]} if (ap or {}).get("arch") else {}),
           "batch_size": c["finetune_batch_size"], "ema_decay": opt["ema_decay"],
           "augmentation": opt["augmentation"], "depth_jitter": opt["depth_jitter"],
           **({"depth_warp": opt["depth_warp"]} if opt["depth_warp"] else {}),
           **({"geom_aug": opt["geom_aug"]} if opt["geom_aug"] else {}),
           **({"train_only": opt["train_only"]} if opt["train_only"] else {}),
           **({"anchor": {"method": opt["anchor"], "strength": opt["anchor_strength"]}} if opt["anchor"] else {}),
           **({"save_iterations": sorted({int(s) for s in save_steps if 0 < int(s) < int(steps)})} if save_steps else {}),
           "sample": sc.sample,
           "workers": int(os.environ.get("INK_FINETUNE_WORKERS") or c["finetune_workers"]),   # data loading only;
           # a small machine (a Windows machine) sets fewer: each worker process loads the libraries again
           "supervision_weight_unit": SUPERVISION_UNIT, "surfaces": surfaces,
           "seed": int(os.environ.get("INK_FINETUNE_SEED", 42)),       # the recipe's 42 unless set (seed studies)
           **(job_extra or {})}
    (out / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
    log(f"fine-tuning the 9 µm model ({tag}): {len(surfaces)} sheets, {steps} steps, from {init.parent.name}/{init.name}"
        + f"; learning rate {lr:g} after a {warm}-step warm-up, augmentation {opt['augmentation']}, depth jitter ± {opt['depth_jitter']}"
        + (f", depth warp ± {opt['depth_warp']:g}" if opt["depth_warp"] else "")
        + (f", geometric / contact / ink augmentation {opt['geom_aug']}" if opt["geom_aug"] else "")
        + (f", only {', '.join(opt['train_only'])} train" if opt["train_only"] else "")
        + (f", anchor SPD λ {opt['anchor_strength']:g}" if opt["anchor"] else "")
        + (f"; {removed} automatic ink pixels left the loss (ink share capped at {max_share})" if removed else "")
        + (f"; your marks ({drawn_px * (sc.pitch_um / 1000) ** 2:.2f} mm²) weigh {weight:g} x, "
           + ", ".join(f"{k} {v:.0%}" for k, v in loss_share.items()) + " of the loss weight on their sheets"
           if drawn_px else ""))
    def train() -> tuple[int, str]:
        with open(out / "train.log", "w", encoding="utf-8") as fh:
            r = subprocess.run([str(paths.official_python()), str(Path(__file__).with_name("ink9um_job.py")),
                                str(out / "job.json")], stdout=fh, stderr=subprocess.STDOUT)
        return r.returncode, (out / "train.log").read_text(encoding="utf-8", errors="replace")

    code, text = train()
    few = re.search(r"sampler has (\d+) patches, fewer than one batch", text)
    if code != 0 and few:                            # a small mark: fewer windows than a batch -> a batch of them
        job["batch_size"] = max(1, int(few.group(1)))
        (out / "job.json").write_text(json.dumps(job, indent=1), encoding="utf-8")
        log(f"only {few.group(1)} windows hold labels: batch {job['batch_size']} instead of {c['finetune_batch_size']}")
        shutil.rmtree(out / "run", ignore_errors=True)
        code, text = train()
    ckpt = out / "run" / f"ckpt_{int(steps):06d}.pth"
    if code != 0 or not ckpt.exists():
        raise RuntimeError(f"the 9 µm model's fine-tune failed (exit {code}); see {out / 'train.log'}:\n"
                           f"{text[-1500:]}")
    losses = [float(v) for v in re.findall(r"loss=([0-9.]+)", text)]
    px_mm2 = (sc.pitch_um / 1000) ** 2
    extra = {int(s): str(out / "run" / f"ckpt_{int(s):06d}.pth") for s in job.get("save_iterations") or []}
    missing = [s for s, p in extra.items() if not Path(p).exists()]
    if missing:
        raise RuntimeError(f"the checkpoints of steps {missing} were not written; see {out / 'train.log'}")
    summary = {"run": str(out), "checkpoint": str(ckpt), "init": str(init), "steps": int(steps),
               **({"checkpoints": {str(s): p for s, p in sorted(extra.items())}} if extra else {}),
               **({"resumed_from": str(init)} if resume else {}),
               "learning_rate": lr, "warmup_steps": warm, "optimizer": opt["optimizer"] or "sgd (the official recipe's)",
               "weight_decay": job["weight_decay"] if "weight_decay" in job else json.loads(
                   Path(job["recipe"]).read_text(encoding="utf-8")).get("weight_decay"),   # else the recipe's
               "job": str(out / "job.json"),                  # every input of the run (re-run: development/rerun_job.py)
               **({"arch": job["arch"]} if "arch" in job else {}), "batch_size": job["batch_size"],
               "ema_decay": opt["ema_decay"], "augmentation": opt["augmentation"],
               "depth_jitter": opt["depth_jitter"], "depth_warp": opt["depth_warp"], "geom_aug": opt["geom_aug"],
               "train_only": opt["train_only"],
               "anchor": job.get("anchor"), **({"hooks": json.loads((out / "hooks.json").read_text(encoding="utf-8"))}
                                               if (out / "hooks.json").exists() else {}),
               "label_smoothing": 0.5, "ema_start": "checkpoint", "seed": job["seed"],
               "supervised_mm2": round(sup_px * px_mm2, 2), "ink_mm2": round(ink_px * px_mm2, 2),
               "ink_px_left_out": removed, "ink_share": shares, "max_ink_share": max_share, "drawn_weight": weight,
               "drawn_mm2": round(drawn_px * px_mm2, 2), "drawn_loss_share": loss_share,
               "loss_first": losses[0] if losses else None,
               "loss_last": losses[-1] if losses else None}
    log(f"9 µm model ({tag}): loss {summary['loss_first']} -> {summary['loss_last']} ({ckpt.name})")
    return summary
