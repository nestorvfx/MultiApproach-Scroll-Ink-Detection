"""`ink9um doctor`: this machine can run the pipeline — the GPU from the official environment's torch, the official
training / inference / preprocessing code, the curated augmentation graph on the GPU on a synthetic batch, the label policy,
the S3 batch downloader (s5cmd)."""
from __future__ import annotations

import json
import time


def _check(name: str, fn, out: list) -> None:
    t0 = time.perf_counter()
    try:
        info = fn() or {}
        out.append({"check": name, "ok": True, **info, "s": round(time.perf_counter() - t0, 1)})
    except Exception as e:                                                    # reported, not raised
        out.append({"check": name, "ok": False, "error": f"{type(e).__name__}: {e}",
                    "s": round(time.perf_counter() - t0, 1)})


def run() -> int:
    res: list[dict] = []

    def gpu():
        import torch

        assert torch.cuda.is_available(), "torch does not see a GPU (driver too old for this torch build?)"
        x = torch.randn(64, 1, 17, 128, 128, device="cuda", dtype=torch.float16)
        conv = torch.nn.Conv3d(1, 16, 3, padding=1).cuda().half()
        conv(x).float().mean().backward()
        p = torch.cuda.get_device_properties(0)
        return {"gpu": p.name, "memory_gb": round(p.total_memory / 1e9, 1), "torch": torch.__version__,
                "cuda": torch.version.cuda}

    def official_code():
        import vesuvius.ink_detection.inference.infer  # noqa: F401
        import vesuvius.ink_detection.preprocessing.clean_labels  # noqa: F401
        import vesuvius.ink_detection.preprocessing.prepare_9um_isotropic_input  # noqa: F401
        import vesuvius.ink_detection.training.train  # noqa: F401
        from ink9um_train import paths

        assert paths.official_recipe().exists(), f"no official recipe at {paths.official_recipe()}"
        return {"recipe": str(paths.official_recipe())}

    def augmentation():
        import numpy as np
        import torch

        from ink9um_train import augment

        a, B, (Z, Y, X) = augment.GpuAugment((17, 128, 128), seed=0), 32, (17, 128, 128)
        rng = np.random.default_rng(0)
        for _ in range(5):
            ink = np.zeros((B, augment.SLABS, Y, X), np.uint8)
            ink[:, :, 40:80, 30:60] = 1
            sup = np.zeros((B, augment.SLABS, Y, X), np.uint8)
            sup[:, :, 20:100, 20:100] = 1
            out = a({"image_u8": torch.from_numpy(rng.integers(0, 256, (B, 1, Z, Y, X)).astype(np.uint8)).cuda(),
                     "norm_const": torch.tensor([[5.0, 250.0, 128.0, 40.0]] * B, dtype=torch.float64).cuda(),
                     "valid_box": torch.tensor([[0, Z, 0, Y, 0, X]] * B).cuda(),
                     "ink_slabs": torch.from_numpy(ink).cuda(), "sup_slabs": torch.from_numpy(sup).cuda()})
            assert tuple(out["image"].shape) == (B, 1, Z, Y, X) and bool(torch.isfinite(out["image"]).all())
            assert set(out["inklabels"].unique().tolist()) <= {0.0, 1.0}
            assert bool(((out["inklabels"] > 0) <= (out["supervision_mask"] > 0)).all()), "ink left supervision"
        return {"graph": augment.NAME, "transforms": list(augment.GRAPH)}

    def label_policy():
        import numpy as np

        from ink9um_train import labels

        ink = np.zeros((400, 400), np.float32)
        ink[100:200, 100:260] = 255
        sup = np.zeros((400, 400), np.float32)
        sup[40:360, 40:360] = 255
        i, s, st = labels.official_policy(labels.pool_integer(ink, 4), labels.pool_integer(sup, 4))
        assert i.shape == (100, 100) and i.sum() == 25 * 40 and s.sum() == 80 * 80, (i.sum(), s.sum(), st)
        return {"ink_px": int(i.sum()), "sup_px": int(s.sum())}

    def downloader():
        import shutil
        import subprocess

        assert shutil.which("s5cmd"), "s5cmd is not on PATH (scripts/setup.sh installs it)"
        return {"s5cmd": subprocess.run(["s5cmd", "version"], capture_output=True, text=True).stdout.strip()}

    for name, fn in (("gpu", gpu), ("official code", official_code), ("augmentation", augmentation),
                     ("label policy", label_policy), ("downloader", downloader)):
        _check(name, fn, res)
    for r in res:
        extra = {k: v for k, v in r.items() if k not in ("check", "ok", "s")}
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['check']:14s} {r['s']:6.1f}s  {json.dumps(extra, default=str)[:300]}",
              flush=True)
    return 0 if all(r["ok"] for r in res) else 1


def _walk(t):
    yield t
    for attr in ("transforms", "transform", "list_of_transforms"):
        v = getattr(t, attr, None)
        if v is None:
            continue
        for c in (v if isinstance(v, (list, tuple)) else [v]):
            yield from _walk(c)
