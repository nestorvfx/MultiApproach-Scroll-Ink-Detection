"""Stage `pretrain`: masked reconstruction of A's network on the extracted patches (mae.py, data.py).

Per step: a batch of uint8 crops (data.py) -> on the GPU the official robust normalisation and A's training
augmentation graph (augment.GpuAugment, the exact module of ink9um_train), the sheet mask carried through the spatial
transforms in the label slot -> a random column mask -> the network reconstructs the hidden columns -> MSE.

Optimiser: AdamW (betas 0.9 / 0.95, weight decay 0.05), linear warm-up then cosine to MIN_LR_FRAC, gradient clipping,
bf16 autocast where the GPU supports it (else fp16 with a scaler), the batch in MICRO_BATCH chunks with gradient
accumulation (memory only: the update is the batch's). A checkpoint every SAVE_EVERY steps (resumable:
model, optimiser, schedule, step, random state of the data stream = its step) plus `latest.pth`; a small image of input
/ hidden / reconstruction every PREVIEW_EVERY steps; metrics.jsonl every LOG_EVERY steps.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .volumes import ROOT


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg.setdefault("reference_config", str(ROOT / "configs" / "reference" / "all1-w256_train_config.json"))
    return cfg


def _lr_lambda(cfg):
    warm, total, floor = int(cfg["warmup_steps"]), int(cfg["steps"]), float(cfg.get("min_lr_frac", 0.01))

    def f(step):
        if step < warm:
            return (step + 1) / warm
        t = min(1.0, (step - warm) / max(1, total - warm))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
    return f


class Schedule:
    """The learning-rate factor per step and the decision to stop.

    "cosine": warm-up then cosine to MIN_LR_FRAC at STEPS (fixed length).
    "wsd" (warm-up / stable / decay): warm-up, then a constant rate until someone decides to stop, then a linear
    cool-down of COOLDOWN_STEPS to MIN_LR_FRAC, then stop. The cool-down starts when the file COOLDOWN appears in the
    run folder (the decision, taken by watching metrics.jsonl and the previews), or in time to end at STEPS. A plateau -
    the mean loss of a PLATEAU_WINDOW-step window improving on the previous one by less than PLATEAU_REL,
    PLATEAU_PATIENCE windows in a row, after PLATEAU_MIN_STEPS - only logs "PLATEAU SIGNAL" (it starts the cool-down
    itself only with plateau.auto_cooldown = true).
    """

    def __init__(self, cfg: dict, run_dir: Path):
        self.kind = cfg.get("schedule", "cosine")
        self.cos = _lr_lambda(cfg)
        self.warm = int(cfg["warmup_steps"])
        self.total = int(cfg["steps"])
        self.floor = float(cfg.get("min_lr_frac", 0.01))
        self.cool = int(cfg.get("cooldown_steps", 4000))
        pl = cfg.get("plateau", {})
        self.window = int(pl.get("window", 2500))
        self.rel = float(pl.get("rel", 0.01))
        self.patience = int(pl.get("patience", 2))
        self.min_steps = int(pl.get("min_steps", 15000))
        self.auto = bool(pl.get("auto_cooldown", False))     # default: the plateau only signals (PLATEAU SIGNAL)
        self.flag = run_dir / "COOLDOWN"
        self.state = {"cooldown_start": None, "reason": None, "windows": [], "acc": 0.0, "n": 0, "flat": 0}

    def factor(self, step: int) -> float:
        if self.kind != "wsd":
            return self.cos(step)
        if step < self.warm:
            return (step + 1) / self.warm
        c0 = self.state["cooldown_start"]
        if c0 is None:
            return 1.0
        t = min(1.0, (step - c0) / max(1, self.cool))
        return 1.0 - (1.0 - self.floor) * t

    def observe(self, step: int, loss: float, log=print) -> None:
        """After a step: account its loss; start the cool-down on a plateau, the flag or the step budget."""
        if self.kind != "wsd" or self.state["cooldown_start"] is not None:
            return
        st = self.state
        st["acc"] += loss
        st["n"] += 1
        reason = None
        if (step + 1) % self.window == 0 and st["n"]:
            mean = st["acc"] / st["n"]
            st["acc"], st["n"] = 0.0, 0
            st["windows"].append([step + 1, mean])
            if len(st["windows"]) >= 2 and step + 1 >= self.warm:
                prev = st["windows"][-2][1]
                rel = (prev - mean) / max(abs(prev), 1e-9)
                st["flat"] = st["flat"] + 1 if rel < self.rel else 0
                log(f"window ending {step + 1}: mean loss {mean:.4f}, improvement {rel * 100:.2f} % "
                    f"({st['flat']} / {self.patience} below {self.rel * 100:.1f} %)")
                if st["flat"] >= self.patience and step + 1 >= self.min_steps:
                    msg = f"plateau: < {self.rel * 100:.1f} % per {self.window} steps, {self.patience} windows"
                    if self.auto:
                        reason = msg
                    elif not st.get("signalled"):
                        st["signalled"] = step + 1                   # advisory: a person decides (touch COOLDOWN)
                        log(f"PLATEAU SIGNAL at step {step + 1}: {msg}; the cool-down starts only on "
                            f"`touch {self.flag}`")
        if reason is None and self.flag.exists():
            reason = "manual (COOLDOWN file)"
        if reason is None and step + 1 >= self.total - self.cool:
            reason = "step budget"
        if reason:
            st["cooldown_start"], st["reason"] = step + 1, reason
            log(f"cool-down starts at step {step + 1} for {self.cool} steps: {reason}")

    def done(self, step: int) -> bool:
        if self.kind != "wsd":
            return step >= self.total
        c0 = self.state["cooldown_start"]
        return (c0 is not None and step >= c0 + self.cool) or step >= self.total


def _preview(path: Path, x, vis, pred, valid, n: int = 4) -> None:
    from PIL import Image

    z = x.shape[2] // 2
    rows = []
    for b in range(min(n, x.shape[0])):
        a = x[b, 0, z].float().cpu().numpy()
        m = vis[b, 0].float().cpu().numpy()
        p = pred[b, z].float().cpu().numpy()
        v = valid[b].float().cpu().numpy()
        lo, hi = np.percentile(a[v > 0], [1, 99]) if (v > 0).any() else (-3, 3)
        to8 = lambda t: (np.clip((t - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)   # noqa: E731
        rows.append(np.concatenate([to8(a), to8(a * m), to8(np.where(m > 0, a, p)), to8(p)], 1))
    Image.fromarray(np.concatenate(rows, 0)).resize((4 * 192, len(rows) * 192)).save(path, quality=85)


def run(cfg_path, run_dir, data_roots=None, resume: bool = True, max_steps: int | None = None,
        device: str = "cuda") -> int:
    import torch

    from . import augment, mae
    from .data import CropDataset, PatchIndex, write_summary

    cfg = load_config(cfg_path)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "previews").mkdir(exist_ok=True)
    roots = data_roots or cfg["data_roots"]
    dev = torch.device(device)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    index = PatchIndex(roots, cfg.get("volume_weights", "equal"))
    write_summary(index, run_dir / "data_summary.json")
    B = int(cfg["batch_size"])
    micro = int(cfg.get("micro_batch", B))                              # forward / backward chunk (memory)
    steps = int(cfg["steps"])
    depth, win = int(cfg.get("depth", 17)), int(cfg.get("window", 256))

    model, _ = mae.build_ink_model(cfg["reference_config"])
    net = mae.MaskedReconstruction(model, out_layers=depth).to(dev)
    if cfg.get("channels_last", False):
        net = net.to(memory_format=torch.channels_last)
    decay, no_decay = [], []
    for n_, p in net.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": float(cfg.get("weight_decay", 0.05))},
                             {"params": no_decay, "weight_decay": 0.0}],
                            lr=float(cfg["lr"]), betas=tuple(cfg.get("betas", (0.9, 0.95))),
                            fused=dev.type == "cuda")
    sched = Schedule(cfg, run_dir)
    base_lrs = [g["lr"] for g in opt.param_groups]
    use_bf16 = cfg.get("amp", "bf16") == "bf16" and dev.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and not use_bf16))
    start = 0
    latest = run_dir / "latest.pth"
    if resume and latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        net.net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if isinstance(ck.get("scheduler"), dict) and "cooldown_start" in ck["scheduler"]:
            sched.state = ck["scheduler"]
        if ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])
        start = int(ck["step"]) + 1
        print(f"resumed at step {start}", flush=True)
    fwd = net
    if cfg.get("compile", False):
        fwd = torch.compile(net)

    seed = int(cfg.get("seed", 0))
    ds = CropDataset(index, length=steps * B, seed=seed, window=win, depth=depth,
                     jitter=int(cfg.get("depth_jitter", 2)))
    sampler = range(start * B, steps * B)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, list(sampler)) if start else ds, batch_size=B, shuffle=False,
        num_workers=int(cfg.get("workers", 8)), pin_memory=True, drop_last=True, persistent_workers=False,
        prefetch_factor=4 if int(cfg.get("workers", 8)) > 0 else None)
    aug = augment.GpuAugment((depth, win, win), seed=seed * 1000003 + 17 + start, device=dev)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 7919 + start)
    mcfg = cfg.get("mask", {})
    unit, ratio = int(mcfg.get("unit", 16)), float(mcfg.get("ratio", 0.6))
    vis_w = float(cfg.get("loss", {}).get("visible_weight", 0.0))
    log_every, save_every = int(cfg.get("log_every", 50)), int(cfg.get("save_every", 5000))
    prev_every = int(cfg.get("preview_every", 2500))
    clip = float(cfg.get("clip", 1.0))
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    metrics = open(run_dir / "metrics.jsonl", "a", encoding="utf-8")
    step = start
    t_last, n_since, wait = time.time(), 0, 0.0
    t_wait = time.time()
    acc_loss = []
    net.train()
    for batch in loader:
        if sched.done(step) or (max_steps is not None and step - start >= max_steps):
            break
        f_lr = sched.factor(step)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * f_lr
        wait += time.time() - t_wait
        u8 = batch["image_u8"].to(dev, non_blocking=True)
        const = batch["norm_const"].to(dev, non_blocking=True)
        valid = batch["valid"].to(dev, non_blocking=True)
        full_box = torch.tensor([0, depth, 0, win, 0, win], device=dev).expand(u8.shape[0], 6)
        with torch.no_grad(), torch.autocast("cuda", enabled=False), augment._fp32_convolutions():
            x = aug.normalize(u8, const, full_box) * valid[:, None, None].float()
            sup = valid[:, None].float().expand(-1, augment.SLABS, -1, -1).contiguous()
            ink = torch.zeros_like(sup)
            x, _, sup = aug.run_graph(x, ink, sup)
        ok = sup > 0.5                                                   # (B, Y, X): sheet pixels after the transform
        vis = mae.random_mask(x.shape[0], win, unit, ratio, dev, gen)
        opt.zero_grad(set_to_none=True)
        st, pred = {"loss_hidden": 0.0}, None
        for s0 in range(0, x.shape[0], micro):                         # gradient accumulation over micro-batches
            sl = slice(s0, s0 + micro)
            share = (min(s0 + micro, x.shape[0]) - s0) / x.shape[0]
            with torch.autocast("cuda", dtype=amp_dtype, enabled=dev.type == "cuda"):
                pred = fwd(x[sl], vis[sl])
            loss, st_ = mae.reconstruction_loss(pred, x[sl, 0], vis[sl], ok[sl], vis_w)
            scaler.scale(loss * share).backward()
            st["loss_hidden"] += st_["loss_hidden"] * share
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
        scaler.step(opt)
        scaler.update()
        sched.observe(step, st["loss_hidden"], log=lambda m: print(m, flush=True))
        acc_loss.append(st["loss_hidden"])
        n_since += 1
        if step % log_every == 0:
            now = time.time()
            sps = n_since * B / max(now - t_last, 1e-6)
            rec = {"step": step, "loss": float(np.mean(acc_loss)), "lr": opt.param_groups[0]["lr"],
                   "grad_norm": float(gn), "samples_per_s": round(sps, 1),
                   "data_wait_frac": round(wait / max(now - t_last, 1e-6), 3), "time": now,
                   "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0,
                   "gpu_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2) if dev.type == "cuda" else 0.0}
            metrics.write(json.dumps(rec) + "\n")
            metrics.flush()
            print(f"step {step} loss {rec['loss']:.4f} lr {rec['lr']:.2e} gn {rec['grad_norm']:.2f} "
                  f"{rec['samples_per_s']} samples/s, data wait {rec['data_wait_frac']}, gpu peak {rec['gpu_peak_gb']} GB",
                  flush=True)
            t_last, n_since, wait, acc_loss = now, 0, 0.0, []
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()                     # the next record: this interval's peak
        if prev_every and step % prev_every == 0:
            n_ = pred.shape[0]
            _preview(run_dir / "previews" / f"step_{step:06d}.jpg", x[-n_:].detach(), vis[-n_:], pred.detach(), ok[-n_:])
        last = sched.done(step + 1)
        if (step + 1) % save_every == 0 or last:
            weights = {"model": net.net.state_dict(), "step": step, "config": cfg, "format": "ink256-pretrain-v1"}
            torch.save(weights, run_dir / f"step_{step + 1:06d}.pth")              # weights only (export.py)
            full = {**weights, "optimizer": opt.state_dict(), "scheduler": sched.state,
                    "scaler": scaler.state_dict()}
            torch.save(full, run_dir / "latest.pth.tmp")                            # resumable
            Path(run_dir / "latest.pth.tmp").replace(latest)
            print(f"saved step {step + 1}", flush=True)
            if last:
                (run_dir / "final.json").write_text(json.dumps({"final_step": step + 1, "checkpoint":
                                                                f"step_{step + 1:06d}.pth", **sched.state}, indent=1),
                                                    encoding="utf-8")
        step += 1
        t_wait = time.time()
    metrics.close()
    return 0
