"""`ink-iter doctor`: the machine can run the pipeline — the GPU, and the 9 µm models (pipeline A and the references B
and C of config `references`) each predict a small synthetic surface through their real inference code."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from ink_iter import paths, zarrs

PITCH_UM = 8.64


def synthetic_surface(layers: int = 33, size: int = 320, seed: int = 0) -> np.ndarray:
    """A papyrus-like stack: a textured body below the middle layer (low layer indices), air above."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    tex = gaussian_filter(rng.normal(0, 1, (layers, size, size)), (1.0, 2.0, 2.0))
    body = (np.arange(layers) <= layers // 2).astype(np.float64)[:, None, None]
    vol = 40 + 90 * body + 25 * tex / tex.std()
    return np.clip(vol, 1, 255).astype(np.uint8)


def _check(name: str, fn, out: list) -> None:
    t0 = time.perf_counter()
    try:
        info = fn() or {}
        out.append({"check": name, "ok": True, **info, "s": round(time.perf_counter() - t0, 1)})
    except Exception as e:                                                    # reported, not raised
        out.append({"check": name, "ok": False, "error": f"{type(e).__name__}: {e}", "s": round(time.perf_counter() - t0, 1)})


def run() -> int:
    res: list[dict] = []
    tmp = Path(tempfile.mkdtemp(prefix="ink_iter_doctor_"))
    zarr_path = tmp / "surface.zarr"
    zarrs.write(zarr_path, synthetic_surface(), chunks=(33, 256, 256))

    def gpu():
        import torch

        assert torch.cuda.is_available(), "torch does not see a GPU"
        p = torch.cuda.get_device_properties(0)
        return {"gpu": p.name, "memory_gb": round(p.total_memory / 1e9, 1), "torch": torch.__version__}

    def ink9um_models():
        from ink_iter import approaches, images

        py = paths.official_python()
        assert py.exists(), f"no official code environment at {py} (scripts/setup.sh step 6)"
        specs = [approaches.ink9um_spec()] + approaches.reference_specs()
        for m in specs:
            assert Path(m["path"]).exists(), f"no checkpoint {m['path']} (scripts/setup.sh step 5)"
        images.save_gray(tmp / "valid.png", np.full((320, 320), 255, np.uint8))
        approaches.run_maps([{"id": "synthetic", "dir": str(tmp), "surface_layer": 16, "out": str(tmp / "maps")}],
                            specs, tmp / "ink9um_job.json")
        out = {}
        for m in specs:
            with np.load(tmp / "maps" / f"{m['id']}.npz") as z:
                assert sorted(z.files) == sorted(v + ("|r" if d == "r" else "") for v in m["views"]
                                                 for d in m["directions"]), f"{m['id']}: maps {z.files}"
                a = z[m["views"][0]].astype(np.float32)
                assert a.shape == (320, 320) and np.isfinite(a).all(), f"{m['id']}: map {a.shape}"
                out[m["id"]] = round(float(a.mean()), 3)
        return {"mean_prob": out}

    try:
        _check("gpu", gpu, res)
        _check("9 µm models", ink9um_models, res)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for r in res:
        extra = {k: v for k, v in r.items() if k not in ("check", "ok", "s")}
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['check']:17s} {r['s']:6.1f}s  {json.dumps(extra, default=str)[:300]}",
              flush=True)
    return 0 if all(r["ok"] for r in res) else 1
