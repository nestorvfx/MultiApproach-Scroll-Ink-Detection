"""Run the official trainer (villa `vesuvius.ink_detection.training.train`, unchanged) on a run's training JSON, with
the curated augmentation graph installed on the GPU (augment.py: the data workers only read the crops; the graph runs
on whole batches before the forward pass) and cuDNN autotuning on (the patch shape is fixed).
compile_model: the network is compiled in place (torch.compile through nn.Module.compile: the same parameters,
state-dict keys and checkpoints; fused kernels for the GPU step)."""
from __future__ import annotations

from pathlib import Path

from ink9um_train import augment

# a short end-to-end check: frequent checkpoints, validation and audits, a short warm-up, and the official trainer's
# inline benchmark (benchmark_summary.json: seconds per step and the share spent waiting for data)
SMOKE = {"save_every": 100, "val_every": 100, "val_steps": 4, "sampling_audit_every": 100, "log_every": 10,
         "warmup_steps": 20, "benchmark": {"enabled": True, "warmup_steps": 50}}


def run(config_path: Path, stop_at: int | None = None, compile_model: bool = False) -> int:
    """Train; with stop_at, the trainer runs as a child process group that is stopped once ckpt_<stop_at>.pth is
    written and settled (the schedule keeps its full length, so the checkpoints are snapshots of the long run)."""
    if not stop_at:
        return _official(config_path, compile_model)
    import json
    import os
    import signal
    import subprocess
    import sys
    import time

    out = Path(json.loads(Path(config_path).read_text())["out_dir"])
    target = out / f"ckpt_{stop_at:06d}.pth"
    code = "import sys; from ink9um_train import train; sys.exit(train._official(sys.argv[1], sys.argv[2] == '1'))"
    p = subprocess.Popen([sys.executable, "-c", code, str(config_path), "1" if compile_model else "0"],
                         start_new_session=True)              # its own group: the data workers stop with it

    def stop(sig) -> None:
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            pass

    try:
        while p.poll() is None:
            if target.exists() and time.time() - target.stat().st_mtime > 60:
                stop(signal.SIGTERM)
                try:
                    p.wait(timeout=300)
                except subprocess.TimeoutExpired:
                    stop(signal.SIGKILL)
                    p.wait()
                stop(signal.SIGKILL)                           # workers that outlived the trainer
                print(f"stopped at step {stop_at}: {target}", flush=True)
                return 0
            time.sleep(30)
    except BaseException:                                   # interrupted: do not leave the trainer running
        stop(signal.SIGKILL)
        raise
    stop(signal.SIGKILL)                                    # the trainer ended on its own (or crashed): its data
    return int(p.returncode or 0)                           # workers go too, so nothing keeps the container alive


def compiled(make):
    """A model factory whose models are compiled in place (nn.Module.compile)."""
    def make_compiled(*args, **kwargs):
        model = make(*args, **kwargs)
        model.compile()
        return model

    return make_compiled


def resume_sampler(skip: int, cls=None) -> None:
    """A resumed run's batch sampler continues where the run stopped: its first `skip` batches (the ones already
    trained on) are drawn and dropped. The official fixed-prior sampler is deterministic from its seed, and its state
    (the recycling queues) carries across loader epochs, so this gives the batch sequence of an uninterrupted run;
    without it a resume replays the run's first batches. Its observed-sampling audit counts the dropped batches too, as
    an uninterrupted run would."""
    if cls is None:
        from vesuvius.ink_detection.training import samplers as S

        cls = S.FixedScrollPriorStratifiedBatchSampler
    original = cls.__iter__
    left = [int(skip)]

    def __iter__(self):
        while left[0] >= len(self):                          # whole loader epochs already trained on
            for _ in original(self):
                pass
            left[0] -= len(self)
        batches = original(self)
        for _ in range(left[0]):
            next(batches)
        left[0] = 0
        yield from batches

    cls.__iter__ = __iter__


COOLDOWN_ENV = "INK9UM_COOLDOWN"   # "<shape>:<original schedule length>:<start step>", shape linear or 1-sqrt; the start
                                   # is fixed, so a cool-down resumed again from one of its own checkpoints continues it


def cooldown_factor(step: int, *, start: int, end: int, length: int, warmup: int, shape: str) -> float:
    """The learning-rate factor of a resumed run's cool-down (Hägele et al. 2024; Hu et al. 2024): from `start` the rate
    decays from the original schedule's value there (the official diffusers cosine over `length` steps with `warmup`
    warm-up steps) to 0 at `end`, linearly or as 1 - sqrt of the progress; before `start` it is the original cosine."""
    import math

    def cosine(s: int) -> float:
        if s < warmup:
            return s / max(1, warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, length - warmup))))

    if step < start:
        return cosine(step)
    x = min(1.0, (step - start) / max(1, end - start))
    return cosine(start) * ((1.0 - x) if shape == "linear" else (1.0 - math.sqrt(x)))


def install_cooldown(official, spec: str) -> None:
    """The trainer's scheduler factory replaced by the cool-down from the spec's start to the run's num_iterations;
    the checkpoint's scheduler state (step, base rates) loads into it unchanged."""
    import torch

    shape, length, start = spec.split(":")
    start = int(start)
    if shape not in ("linear", "1-sqrt"):
        raise ValueError(f"{COOLDOWN_ENV}: shape {shape!r} (linear or 1-sqrt)")

    def factory(optimizer, config):
        end, warmup = int(config.max_steps), int(config.scheduler.warmup_steps)
        print(f"cool-down: {shape} from step {start} (factor {cooldown_factor(start, start=start, end=end, length=int(length), warmup=warmup, shape=shape):.4f} "
              f"of the original {length}-step cosine) to 0 at {end}", flush=True)
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: cooldown_factor(
            s, start=start, end=end, length=int(length), warmup=warmup, shape=shape))

    official.create_training_scheduler = factory


def _official(config_path, compile_model: bool = False) -> int:
    import json

    import torch

    import os

    cfg = json.loads(Path(config_path).read_text())
    if cfg.get("mode") != "flat":
        raise ValueError("the GPU augmentation (augment.py) is for the flat mode")
    step = None
    if cfg.get("checkpoint"):                                # resumed: the trainer restarts at the saved step + 1
        step = torch.load(cfg["checkpoint"], map_location="cpu", mmap=True, weights_only=False)["step"]
        resume_sampler(int(step) + 1)
        print(f"resume: the batch sampler skips the {int(step) + 1} batches already trained on", flush=True)
    torch.backends.cudnn.benchmark = True
    augment.install(patch_size=cfg["patch_size"], seed=int(cfg.get("seed", 0)) * 1000003 + 17)
    from ink9um_train import geom_aug

    geom_aug.install_from_env(augment.GpuAugment)           # INK9UM_GEOM_AUG: contact / flattening (off when unset)
    from ink9um_train import overlap

    overlap.install(augment.INSTANCE)                       # INK9UM_AUG_OVERLAP=1: the augmentation one batch ahead
    from ink9um_train import r3d

    r3d.install()                                           # INK9UM_ARCH=r3d50: the 1667 network (r3d.py)
    if compile_model:                                       # the trainer imports make_model from here when it runs
        import vesuvius.ink_detection.models.model as M

        M.make_model = compiled(M.make_model)
    from vesuvius.ink_detection.training import train as official

    if os.environ.get(COOLDOWN_ENV):
        if step is None:
            raise ValueError(f"{COOLDOWN_ENV} is for a resumed run (--resume)")
        install_cooldown(official, os.environ[COOLDOWN_ENV])
    if r3d.active():
        r3d.skip_he_init(official)
    return int(official.main([str(config_path)]) or 0)
